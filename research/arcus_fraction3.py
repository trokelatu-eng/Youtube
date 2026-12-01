#!/usr/bin/env python3
"""Bounded digit-conservation, fractionation and color-order tests for Arcus Grid.

No plaintext scoring is used. A proposed relation must predict the other observed
channel. Exact negative results apply only to the explicitly defined families.
"""
from pathlib import Path
import json, itertools, collections
import numpy as np

P = Path(__file__).resolve().parent
D = json.loads((P/'arcus_data.json').read_text())
R = D['records']; C = 'ROYGBIV'
S = {side: np.array([(ord(r[side+'Coord'][0])-65, int(r[side+'Coord'][1])-1)
                    for r in R], dtype=np.int16).reshape(96,6,2)
     for side in ['morse','visual']}
COL = {side: np.array([C.find(r[side+'Color']) for r in R]).reshape(96,6)
       for side in ['morse','visual']}

def histogram(a, n=6):
    return np.array([(a==i).sum(axis=-1) for i in range(n)]).T.astype(np.int16)

axes = {side: [histogram(a[:,:,i]) for i in (0,1)] for side,a in S.items()}
raw_hist = {side: sum(axes[side]) for side in S}
raw_matches = np.all(raw_hist['morse']==raw_hist['visual'],axis=1)
shape_matches = np.all(np.sort(raw_hist['morse'],axis=1)==np.sort(raw_hist['visual'],axis=1),axis=1)
perms = np.array(list(itertools.permutations(range(6))),dtype=np.int16)

def independent_axis_test(hists, label):
    """Exhaustive histograms under four globally fixed axis bijections.

    Fix the Morse-letter common alphabet to identity without loss of generality.
    Three permutations remain (720^3 = 373,248,000 possibilities), compared by
    meet-in-the-middle. Every tested video/block must conserve its histogram.
    """
    mx,my = hists['morse']; vx,vy = hists['visual']
    m = np.stack([mx + my[:,p] for p in perms])
    x = np.stack([vx[:,p] for p in perms]); y = np.stack([vy[:,p] for p in perms])
    buckets = collections.defaultdict(list)
    for i,z in enumerate(m): buckets[z.tobytes()].append(i)
    survivors = 0; examples = []
    for i,z in enumerate(x):
        zsum = y+z
        for j,q in enumerate(zsum):
            hits = buckets.get(q.tobytes(),())
            survivors += len(hits)
            for h in hits:
                if len(examples)<5:
                    examples.append({'morse_number_count_order':perms[h].tolist(),
                                     'visual_letter_count_order':perms[i].tolist(),
                                     'visual_number_count_order':perms[j].tolist()})
    return {'scope':label,'all_possible_triples':720**3,'surviving_axis_labelings':survivors,
            'examples':examples,'counts_are_in_common_label_order':True}

global_hists = {s:[x.sum(axis=0,keepdims=True) for x in h] for s,h in axes.items()}
verified_hists = {s:[x[[0,6],:] for x in h] for s,h in axes.items()}
all_hists = {s:[x for x in h] for s,h in axes.items()}
cons = {'raw_per_video_matches':[i+1 for i,b in enumerate(raw_matches) if b],
        'even_arbitrary_common_six_symbol_relabeling_per_video_matches':[i+1 for i,b in enumerate(shape_matches) if b],
        'video1_counts':{s:raw_hist[s][0].tolist() for s in S},
        'global_counts':{s:raw_hist[s].sum(axis=0).tolist() for s in S},
        'axis_relabeling_checks':[independent_axis_test(global_hists,'whole 576-event stream'),
                                 independent_axis_test(verified_hists,'video1 and video7, each conserved separately'),
                                 independent_axis_test(all_hists,'all96 videos, each conserved separately')]}

# Independent, smaller certificate for the global four-axis conservation test:
# choose the relative labeling of each channel's two axes, then sort the six
# totals. A further relabeling between channels can only permute these totals.
profiles={}; axis_totals={}
for side in S:
    x,y=[h.sum(axis=0).tolist() for h in axes[side]]
    axis_totals[side]={'letter':x,'number':y}
    profiles[side]={tuple(sorted(x[i]+p[i] for i in range(6)))
                    for p in itertools.permutations(y)}
cons['global_axis_certificate']={'axis_totals':axis_totals,
    'distinct_sorted_sum_profiles':{side:len(p) for side,p in profiles.items()},
    'intersection':sorted(profiles['morse']&profiles['visual']),
    'description':'Each of 720 relative axis labelings per channel yields a six-bin total profile. No common sorted profile means no four-axis bijections can conserve digits, under any global transposition.'}

triplet_variants=[]
v_counts=collections.Counter(r['visual'] for r in R)
for missing_color in C:
    m_counts=collections.Counter(r['morse'] if '?' not in r['morse']
                                else r['morse'][:2]+missing_color for r in R)
    triplet_variants.append({'missing_color':missing_color,
       'same_frequency_multiset':sorted(m_counts.values())==sorted(v_counts.values()),
       'max_morse_count':max(m_counts.values()),'max_visual_count':max(v_counts.values()),
       'completed_B6_count':m_counts['B6'+missing_color]})
global_triplet={'description':'Any pure event transposition followed or preceded by a fixed bijective 252-symbol renaming must conserve the multiset of symbol frequencies.',
    'visual_witness':{'triplet':'C5B','count':v_counts['C5B'],
      'occurrences':[{'video':r['video'],'position':r['position']} for r in R if r['visual']=='C5B']},
    'seven_completions_of_unknown_morse_color':triplet_variants}

def score(xs,ys,meta):
    """Fit and chronological prediction; freeze first48-video table for holdout."""
    buckets=collections.defaultdict(collections.Counter);last={};repeat=correct=0;first={};conflict=None
    train=collections.defaultdict(collections.Counter)
    for x,y,r in zip(xs,ys,meta):
        x=int(x);y=int(y)
        if x in last:repeat+=1;correct+=last[x]==y
        if x in first and first[x][0]!=y and conflict is None:
            conflict={'input':x,'first_output':first[x][0],'first_at':first[x][1],
                      'second_output':y,'second_at':r}
        first.setdefault(x,(y,r));last[x]=y;buckets[x][y]+=1
        if r['video']<=48:train[x][y]+=1
    table={x:min(z,key=lambda y:(-z[y],y)) for x,z in train.items()}
    ntest=nseen=ntestcorrect=0
    for x,y,r in zip(xs,ys,meta):
        if r['video']<=48:continue
        ntest+=1
        if int(x) in table:nseen+=1;ntestcorrect+=table[int(x)]==int(y)
    return {'n':len(xs),'distinct_inputs':len(buckets),'contradictory_inputs':sum(len(z)>1 for z in buckets.values()),
            'best_fixed_function_fit':sum(max(z.values()) for z in buckets.values()),
            'repeated_inputs_chronological':repeat,'correct_last_seen_prediction':correct,
            'test_first48_to_last48':{'n':ntest,'known_inputs':nseen,'correct':ntestcorrect},
            'first_conflict':conflict}

def flat(a):return a[:,0]*6+a[:,1]

def fractionate(a,mode,period):
    """F: write x's then y's, read pairs. I: read flattened pairs in halves."""
    out=[]
    for start in range(0,len(a),period):
        q=a[start:start+period];n=len(q)
        if mode=='forward':z=np.concatenate([q[:,0],q[:,1]]).reshape(n,2)
        elif mode=='inverse':z=q.reshape(-1).reshape(2,n).T
        else:z=q.copy()
        out.append(z)
    return np.concatenate(out)

meta=[{'video':r['video'],'position':r['position']} for r in R]
periods=[2,3,6,12,36,96,576]
fraction=[]
for source,target in [('morse','visual'),('visual','morse')]:
    a=S[source].reshape(-1,2);b=S[target].reshape(-1,2)
    for mode in ('identity','forward','inverse'):
        for period in ([1] if mode=='identity' else periods):
            # Independent axis reversals before transposition are nonredundant
            # when the two components change their output-axis role.
            for reverse_x,reverse_y in ([(False,False)] if mode=='identity' else itertools.product([False,True],repeat=2)):
                z=a.copy()
                if reverse_x:z[:,0]=5-z[:,0]
                if reverse_y:z[:,1]=5-z[:,1]
                f=fractionate(z,mode,period)
                fraction.append({'source':source,'target':target,'mode':mode,'period':period,
                                 'reverse_source_axes':[reverse_x,reverse_y],**score(flat(f),flat(b),meta)})

def order_for(v,method):
    if method=='chronological':return list(range(6))
    if method=='reverse':return list(range(5,-1,-1))
    side,direction=method.split('_')
    c=COL[side][v]
    if -1 in c:return None
    return sorted(range(6),key=lambda j:(int(c[j]) if direction=='asc' else -int(c[j]),j))

orders=['chronological','reverse','morse_asc','morse_desc','visual_asc','visual_desc']
colored=[]
for source,target in [('morse','visual'),('visual','morse')]:
    for so,to in itertools.product(orders,repeat=2):
        for mode in ('identity','forward','inverse'):
            xs=[];ys=[];mm=[];omitted=[]
            for v in range(96):
                oi=order_for(v,so);oj=order_for(v,to)
                if oi is None or oj is None:omitted.append(v+1);continue
                x=fractionate(S[source][v,oi,:],mode,6);y=S[target][v,oj,:]
                xs.extend(flat(x));ys.extend(flat(y));mm.extend([{'video':v+1,'slot_after_order':j+1} for j in range(6)])
            colored.append({'source':source,'target':target,'source_order':so,'target_order':to,'mode':mode,
                            'omitted_videos_for_unknown_sort_key':omitted,**score(xs,ys,mm)})

# A whole-symbol transposition followed by a fixed unknown 36-symbol renaming
# preserves each symbol's frequency fingerprint over videos, possibly permuted.
# This is stronger than checking an arbitrarily chosen positional ordering.
def symbol_fingerprints(kind,n):
    counts={}
    for side in S:
        vals = flat(S[side].reshape(-1,2)).reshape(96,6) if kind=='coordinate' else COL[side]
        good_videos=[v for v in range(96) if kind=='coordinate' or -1 not in COL['morse'][v]]
        counts[side]=np.stack([(vals[good_videos,:]==i).sum(axis=1) for i in range(n)],axis=1)
    fp={side:collections.Counter(counts[side][:,i].tobytes() for i in range(n)) for side in S}
    mismatches=fp['morse']!=fp['visual']
    # Independent one-video necessary condition ignores which symbol is which.
    same = np.all(np.sort(counts['morse'],axis=1)==np.sort(counts['visual'],axis=1),axis=1)
    return {'domain':kind,'n_symbols':n,'videos':len(good_videos),
            'one_fixed_bijection_can_preserve_all_video_multisets':not mismatches,
            'independent_per_video_count_shapes_agree':[good_videos[j]+1 for j,t in enumerate(same) if t],
            'fingerprint_multiset_overlap':sum((fp['morse']&fp['visual']).values()),
            'first_shape_mismatch':next((good_videos[j]+1 for j,t in enumerate(same) if not t),None)}

out={'source_sha256':D['sha256'],'n_events':576,
     'scope':'Pure observed-coordinate digit fractionation, bounded explicit Bifid-style axis concatenation and rainbow stable sorts; no plaintext search, no arbitrary hidden 36-cell coordinate reconstruction.',
     'conservation':cons,'canonical_fractionations':fraction,'color_order_fractionations':colored,
     'global_triplet_transposition_with_bijection':global_triplet,
     'whole_symbol_transposition_with_fixed_bijection':[symbol_fingerprints('coordinate',36),symbol_fingerprints('color',7)],
     'limitations':['Tests of fixed maps do not cover evolving secret states or arbitrary varying alphabets.',
                    'Digit conservation holds only when the observed coordinates themselves are transposed, possibly after the explicitly tested fixed axis relabelings.',
                    'A hidden nonlinear 36-cell coordinate assignment can destroy observed digit invariants and is not ruled out.',
                    'Last-seen table predictions use only earlier output labels; a block fractionation may require future source components within its block, so this is not claimed to be a real-time predictor.',
                    'First48-to-last48 fit is frozen, but comparing many variants is exploratory. The period576 transform spans the split and is treated as an offline full-input transform, not independent-stream validation.',
                    'Color sorts with unknown Morse color omit the whole affected video only for independent six-event models; no event is silently removed from a continuous fractionation stream.']}
(P/'arcus_fraction3_results.json').write_text(json.dumps(out,indent=2)+'\n')
def best(a,key):
    return sorted(a,key=lambda x:key(x),reverse=True)[:3]
summary={'axis_conservation':cons,
         'canonical_models':len(fraction),'canonical_exact':[x for x in fraction if x['contradictory_inputs']==0],
         'canonical_best_holdout':best(fraction,lambda x:x['test_first48_to_last48']['correct']),
         'color_order_models':len(colored),'color_order_exact':[x for x in colored if x['contradictory_inputs']==0],
         'color_order_best_holdout':best(colored,lambda x:x['test_first48_to_last48']['correct']),
         'whole_symbol_transposition':out['whole_symbol_transposition_with_fixed_bijection'],
         'global_triplet_transposition':global_triplet}
(P/'arcus_fraction3_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
