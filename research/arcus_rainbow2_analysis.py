"""Bounded rainbow/demultiplex structural tests. Input is local source transcript.
No natural-language substring hunting; permutation tests retain block marginals.
"""
import json, collections, math, itertools
import numpy as np
from scipy.stats import chisquare, chi2_contingency

SOURCE='arcus_data.json'
OUT='arcus_rainbow2_results.json'
raw=json.load(open(SOURCE)); videos=raw['videos']
records=[r for v in videos for r in v['records']]
colors='ROYGBIV'; rng=np.random.default_rng(20261130)
result={'source_sha256':raw['sha256'],'seed':20261130,'n':len(records),
        'caveat':'Only videos 1 and 7 independently validated from media; same-position Morse/visual pairing is a hypothesis.'}

def known(r): return len(r['morse'])==3 and r['morse'][2] in colors
good=[r for r in records if known(r)]
def at(r): return {'video':r['video'],'position':r['position'],'morse':r['morse'],'visual':r['visual']}
def coord(r,side):
    s=r[side+'Coord']
    return (ord(s[0])-65)*6+int(s[1])-1 if s[0] in 'ABCDEF' and s[1] in '123456' else -1

# 1. Within-video color diversity and literal rainbow ordering.
def stats(a):
    counts=np.stack([(a==k).sum(1) for k in range(7)],1)
    return np.array([(counts>0).sum(1).tolist().count(6),
        (counts*(counts-1)//2).sum(), (a[:,:-1]==a[:,1:]).sum(),
        (((a[:,1:]-a[:,:-1])%7)==1).sum(),
        (((a[:,1:]-a[:,:-1])%7)==6).sum()],dtype=float)

diversity={}
for side in ['visual','morse']:
    a=np.array([colors.find(r[side+'Color']) for r in records]).reshape(96,6)
    # Missing Morse color is omitted from all pair counts. Six-distinct count
    # requires six known colors, never treats '?' as an eighth color.
    def safe_stats(x):
        s=stats(x)
        valid=(x[:,:-1]>=0)&(x[:,1:]>=0)
        s[2]=((x[:,:-1]==x[:,1:])&valid).sum()
        for i,k in [(3,1),(4,6)]:s[i]=((((x[:,1:]-x[:,:-1])%7)==k)&valid).sum()
        return s
    obs=safe_stats(a); sims=[]
    for _ in range(5000):
        p=a.reshape(8,72).copy()
        for block in p:rng.shuffle(block)
        sims.append(safe_stats(p.reshape(96,6)))
    sims=np.array(sims)
    block_tables=np.array([[(b==c).sum() for c in range(7)] for b in a.reshape(8,72)])
    position_tables=np.array([[(a[:,p]==c).sum() for c in range(7)] for p in range(6)])
    pchron=chi2_contingency(block_tables,correction=False)
    pposition=chi2_contingency(position_tables,correction=False)
    global_counts=np.array([(a==c).sum() for c in range(7)])
    pg=chisquare(global_counts)
    diversity[side]={'stat_names':['six_distinct_videos','same_color_within_video_pairs','same_adjacent','successor_mod7','predecessor_mod7'],
       'observed':obs.tolist(),'permutation_mean':sims.mean(0).tolist(),'permutation_sd':sims.std(0).tolist(),
       'permutation_min':sims.min(0).tolist(),'permutation_max':sims.max(0).tolist(),
       'p_upper':((1+(sims>=obs).sum(0))/5001).tolist(),'p_lower':((1+(sims<=obs).sum(0))/5001).tolist(),
       'counts':dict(zip(colors,global_counts.tolist())),
       'global_uniform_chisquare':{'stat':pg.statistic,'p':pg.pvalue},
       '12_video_block_color_counts':block_tables.tolist(),'chronology_chisquare':{'stat':pchron.statistic,'df':int(pchron.dof),'p':pchron.pvalue},
       'position_color_counts':position_tables.tolist(),'position_chisquare':{'stat':pposition.statistic,'df':int(pposition.dof),'p':pposition.pvalue},
       'unique_colors_per_video_hist':dict(collections.Counter((np.stack([(a==k).sum(1) for k in range(7)],1)>0).sum(1).tolist())),
       'same_color_pairs_by_block':[float(safe_stats(b.reshape(12,6))[1]) for b in a.reshape(8,72)],
       'full_monotonic_rainbow_videos':{str(step):[i+1 for i,b in enumerate(a) if (b>=0).all() and (((b[1:]-b[:-1])%7)==step).all()] for step in (1,6)}}
result['color_diversity']=diversity

# 2. A video's six mColor -> vColor edges as a rainbow-spanning path.
paths=[]; degree_pass=[]
for v in videos:
    rr=v['records']
    if not all(known(r) for r in rr): continue
    edges=[(r['morseColor'],r['visualColor']) for r in rr]
    src=collections.Counter(a for a,b in edges); dst=collections.Counter(b for a,b in edges)
    if all(src[c]<=1 and dst[c]<=1 for c in colors):
        degree_pass.append(v['video'])
        starts=[c for c in colors if src[c]==1 and dst[c]==0]
        ends=[c for c in colors if src[c]==0 and dst[c]==1]
        if len(starts)==1 and len(ends)==1:
            edge=dict(edges); p=[starts[0]]
            while p[-1] in edge and len(p)<=7:p.append(edge[p[-1]])
            if len(p)==7 and len(set(p))==7:paths.append({'video':v['video'],'path':''.join(p)})
result['six_color_edges_as_7color_path']={'degree_constraint_pass':degree_pass,'hamiltonian_paths':paths}

# 3. Fixed rainbow-table column functions on directly observed states.
def determinism(input_side,output_side,shift=0):
    seen={}; contradictions=[]; repeats=0; equal=0
    for v in videos:
        rr=v['records']
        for p,r in enumerate(rr):
            q=p+shift
            if q<0 or q>=6:continue
            target=rr[q]
            if not known(r) or not known(target):continue
            k=(p,r[input_side]); value=target[output_side]
            if k in seen:
                repeats+=1
                if seen[k][0]==value:equal+=1
                elif len(contradictions)<12:contradictions.append({'key':k,'first':at(seen[k][1]),'second':at(r),'first_output':seen[k][0],'second_output':value})
            else:seen[k]=(value,r)
    return {'distinct_keys':len(seen),'repeat_occurrences':repeats,'same_as_first':equal,'different_from_first':repeats-equal,'contradiction_examples':contradictions}
result['phase_conditioned_direct_functions']={f'{a}_to_{b}_shift{s}':determinism(a,b,s) for a,b in [('morse','visual'),('visual','morse')] for s in (-1,0,1)}
literal={}
for aa,bb in [('morse','visual'),('visual','morse'),('visual','visual'),('morse','morse')]:
    for suffix in ['', 'Coord','Color']:
        pairs=[(a,b) for a,b in zip(records,records[1:]) if a['video']==b['video'] and known(a) and known(b)]
        matches=[{'a':at(a),'b':at(b)} for a,b in pairs if a[aa+suffix]==b[bb+suffix]]
        literal[aa+suffix+'->next_'+bb+suffix]={'matches':len(matches),'n':len(pairs),'first_examples':matches[:4]}
result['literal_adjacent_chaining']=literal

# 4. Demultiplex into 7 stable chronological channels, then test periodic
# coordinate equality. Null shuffles within a color and a 12-video block.
def val(r,typ):
    if typ=='morseCoord':return coord(r,'morse')
    if typ=='visualCoord':return coord(r,'visual')
    if typ=='coordinateDelta36':return (coord(r,'visual')-coord(r,'morse'))%36
    if typ=='componentDelta6':
        m=coord(r,'morse'); v=coord(r,'visual')
        return ((v//6-m//6)%6)*6+(v%6-m%6)%6

selectors=['morseColor','visualColor']; targets=['morseCoord','visualCoord','coordinateDelta36','componentDelta6']
families=[]
for selector in selectors:
    for target in targets:
        channels=[]
        for c in colors:
            # Selection by visual color uses all 576 records: the one unknown
            # Morse color does not make either coordinate unknown.
            rr=[r for r in records if r[selector]==c]
            channels.append((np.array([val(r,target) for r in rr]),np.array([(r['video']-1)//12 for r in rr])))
        families.append((selector,target,channels))
lags=list(range(1,37))
def lagstats(channels):
    return [sum(int((a[:-lag]==a[lag:]).sum()) for a,_ in channels if len(a)>lag) for lag in lags]
observed=np.array([lagstats(ch) for _,_,ch in families],float)
sim=[]
for _ in range(1000):
    trial=[]
    for selector,target,ch in families:
        pp=[]
        for a,b in ch:
            x=a.copy()
            for block in range(8):
                idx=np.where(b==block)[0];x[idx]=rng.permutation(x[idx])
            pp.append((x,b))
        trial.append(lagstats(pp))
    sim.append(trial)
sim=np.array(sim,dtype=float); mean=sim.mean(0);sd=sim.std(0);sd[sd==0]=1
zs=(observed-mean)/sd; nullmax=np.max(np.abs((sim-mean)/sd),axis=(1,2)); maxz=float(np.abs(zs).max())
ranked=[]
for f,(selector,target,ch) in enumerate(families):
    for j,lag in enumerate(lags):ranked.append({'selector':selector,'target':target,'lag':lag,'observed':observed[f,j],'expected':mean[f,j],'sd':sd[f,j],'z':zs[f,j],
        'raw_p_two_sided':(1+np.sum(np.abs(sim[:,f,j]-mean[f,j])>=abs(observed[f,j]-mean[f,j])))/1001})
ranked.sort(key=lambda x:abs(x['z']),reverse=True)
result['demultiplex_lag_scan']={'n_tests':len(families)*len(lags),'n_permutations':1000,
   'null':'permute targets independently within chosen color and 12-video block; each channel stays chronological',
   'global_max_abs_z':maxz,'maxT_familywise_p':(1+int((nullmax>=maxz).sum()))/1001,
   'strongest_20':ranked[:20],
   'channel_lengths':{sel:{c:sum(r[sel]==c for r in records) for c in colors} for sel in selectors}}

# Long repeated substrings per channel, all coordinates; no interpretations.
repeats={}
for selector,target,ch in families:
    max_repeat=0; examples=[]
    for ci,(arr,blocks) in enumerate(ch):
        a=arr.tolist()
        for n in range(2,min(len(a)//2,12)+1):
            chunks=collections.defaultdict(list)
            for i in range(len(a)-n+1):chunks[tuple(a[i:i+n])].append(i)
            found=[(x,ix) for x,ix in chunks.items() if any(j-i>=n for i,j in itertools.combinations(ix,2))]
            if found and n>=max_repeat:
                if n>max_repeat:examples=[]; max_repeat=n
                examples.extend({'color':colors[ci],'values':x,'starts':ix} for x,ix in found[:2])
    repeats[selector+'->'+target]={'longest_nonoverlapping_repeated_subsequence':max_repeat,'examples':examples[:6]}
result['demultiplex_long_repeats']=repeats

# Export raw channels, including complete coordinates, for independent follow-up.
result['demultiplex_channels']={selector:{c:[at(r) for r in records if r[selector]==c] for c in colors} for selector in selectors}
json.dump(result,open(OUT,'w'),indent=2)
print(json.dumps({k:v for k,v in result.items() if k not in ['demultiplex_channels','literal_adjacent_chaining']},indent=2))
