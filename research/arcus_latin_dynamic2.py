#!/usr/bin/env python3
"""Bounded necessary-constraint tests for dynamic Latin/quasigroup hypotheses.
Reads only the provided transcript. Outputs results with explicit repeat counts.
No solver result here establishes completion of a partial Latin square.
"""
import json, itertools, collections, pathlib
P=pathlib.Path(__file__).parent
DATA=json.loads((P/'arcus_data.json').read_text())
R=DATA['records']; C='ROYGBIV'

def coord(s): return (ord(s[0])-65)*6+int(s[1])-1
def val(r,side,domain):
    s=r['morse' if side=='m' else 'visual']
    if domain=='coord': return coord(s)
    if domain=='x': return ord(s[0])-65
    if domain=='y': return int(s[1])-1
    if domain=='color': return C.find(s[2]) if s[2] in C else None
    if domain=='triplet': return 7*coord(s)+C.index(s[2]) if s[2] in C else None

def ref(r):return {'index':r['index'],'video':r['video'],'position':r['position'],'morse':r['morse'],'visual':r['visual']}
def fit(pairs):
    buckets=collections.defaultdict(collections.Counter); last={}; repeats=correct=0
    for a,b,i in pairs:
        if a in last:
            repeats+=1;correct+=last[a]==b
        last[a]=b;buckets[a][b]+=1
    contradictions=[(a,b) for a,b in buckets.items() if len(b)>1]
    return {'n':len(pairs),'distinctKeys':len(buckets),'repeatedKeys':sum(sum(b.values())>1 for b in buckets.values()),'contradictoryKeys':len(contradictions),'bestFixedMapMatches':sum(max(b.values()) for b in buckets.values()),'chronologicalPredictable':repeats,'chronologicalCorrect':correct}

# First-order quasigroup e-transformation: current output = Q(previous output, current input).
# Transposing Q exchanges two cancellation tests and adds no independent model.
def e_test(ins,outs,di,do,reset,state='fixed'):
    def phase(i):
        if state=='fixed': return 0
        base,period=state.split('_')
        return (i if base=='event' else R[i]['video']-1)%int(period)
    constraints=[]
    for i,r in enumerate(R):
        if i==0 or (reset and r['position']==1):continue
        a=val(r,ins,di);b=val(r,outs,do);prev=val(R[i-1],outs,do)
        if None not in (a,b,prev):constraints.append((prev,a,b,i))
    result={'input':ins+':'+di,'output':outs+':'+do,'boundary':'independent_leader_per_video' if reset else 'continuous','tableState':state,'nConstraints':len(constraints),'domainSize':{'triplet':252,'coord':36,'color':7,'x':6,'y':6}[di],'constraints':{}}
    for name,keyfn,vfn in [
        ('function',lambda p,a,b:(p,a),lambda p,a,b:b),
        ('row_cancellation',lambda p,a,b:(p,b),lambda p,a,b:a),
        ('column_cancellation',lambda p,a,b:(a,b),lambda p,a,b:p)]:
        pairs=[((phase(i),*keyfn(p,a,b)),vfn(p,a,b),i) for p,a,b,i in constraints]
        f=fit(pairs);seen={};first=None;verified=None
        for k,v,i in pairs:
            if k in seen and seen[k][0]!=v:
                j=seen[k][1]
                witness={'firstPrevious':ref(R[j-1]),'firstCurrent':ref(R[j]),'secondPrevious':ref(R[i-1]),'secondCurrent':ref(R[i]),'key':k,'firstValue':seen[k][0],'secondValue':v}
                if first is None:first=witness
                if all(R[t]['video'] in (1,7) for t in (j-1,j,i-1,i)) and verified is None:verified=witness
            if k not in seen:seen[k]=(v,i)
        f['firstConflict']=first;f['verifiedVideos1or7Conflict']=verified
        result['constraints'][name]=f
    result['locallyConsistent']=all(not x['contradictoryKeys'] for x in result['constraints'].values())
    if reset:
        # Necessary additional constraint for a *single* common leader used in every video.
        firsts=[(val(r,ins,di),val(r,outs,do),i) for i,r in enumerate(R) if r['position']==1]
        firsts=[t for t in firsts if None not in t[:2]]
        result['commonLeaderFirstEventFunction']=fit([((phase(i),a),b,i) for a,b,i in firsts])
        result['commonLeaderFirstEventInjection']=fit([((phase(i),b),a,i) for a,b,i in firsts])
    return result

e=[]
for ins,outs in [('m','v'),('v','m')]:
    for di,do in [('triplet','triplet'),('coord','coord'),('color','color')]+list(itertools.product('xy',repeat=2)):
        for reset in [False,True]:e.append(e_test(ins,outs,di,do,reset))

e_periodic=[]
for ins,outs in [('m','v'),('v','m')]:
    for domain in ['triplet','coord','color']:
        for reset in [False,True]:
            for state in ['event_6','event_7','video_6','video_7']:
                e_periodic.append(e_test(ins,outs,domain,domain,reset,state))

# Periodic state selects a fixed full-triplet table; fewer than 7 states only.
periodic=[]
for base in ['event','video']:
    for period in [2,3,6,7]:
        pairs=[]
        for r in R:
            a=val(r,'m','triplet');b=val(r,'v','triplet')
            if a is None:continue
            state=(r['index'] if base=='event' else r['video']-1)%period
            pairs.append(((state,a),b,r['index']))
        periodic.append({'state':base,'period':period,**fit(pairs)})

# Sparse transformations. p[physical coordinate] = label in the initial table.
# Full row/column permutations preserve any Latin square. Selected-line cyclic
# shifts below are a separate evolving-grid family, not a proof of Latin structure.
def move(p,kind,mx,my,vx,vy,sign):
    q=p[:]
    if kind in ('swap_rows','swap_rows_columns'):
        for x in range(6):q[x*6+my],q[x*6+vy]=q[x*6+vy],q[x*6+my]
    if kind in ('swap_columns','swap_rows_columns'):
        for y in range(6):q[mx*6+y],q[vx*6+y]=q[vx*6+y],q[mx*6+y]
    if kind.startswith('shift_'):
        axis,which=kind.split('_')[1:]
        if axis=='row':
            y=my if which=='m' else vy
            for x in range(6):q[x*6+y]=p[((x-sign)%6)*6+y]
        else:
            x=mx if which=='m' else vx
            for y in range(6):q[x*6+y]=p[x*6+(y-sign)%6]
    return q

def dynamic(kind,sign,side,cadence,layers):
    pm=[list(range(36)) for _ in range(7)];pv=[list(range(36)) for _ in range(7)]
    pairs=[];witness=None;seen={}
    # Color-controlled updates are tested only before the single unknown color.
    # Any prefix contradiction already rejects an exact model for the entire run.
    records=R[:161] if layers!='shared' else R
    for r in records:
        mc,vc=val(r,'m','coord'),val(r,'v','coord');mcol=val(r,'m','color');vcol=val(r,'v','color')
        mi=0 if layers=='shared' else mcol;vi=0 if layers=='shared' else vcol
        if mcol is not None:
            a=pm[mi][mc]*7+mcol;b=pv[vi][vc]*7+vcol
            pairs.append((a,b,r['index']))
            if a in seen and seen[a][0]!=b and witness is None:
                witness={'first':ref(R[seen[a][1]]),'second':ref(r),'normalizedMorse':a,'normalizedVisualFirst':seen[a][0],'normalizedVisualSecond':b}
            if a not in seen:seen[a]=(b,r['index'])
        if cadence=='last_event_video' and r['position']!=6:continue
        if cadence=='first_event_video' and r['position']!=1:continue
        for s,pp in [('m',pm),('v',pv)]:
            if side not in (s,'both'):continue
            if layers=='shared':idx=0
            elif layers=='own':idx=mcol if s=='m' else vcol
            elif layers=='mcolor':idx=mcol
            else:idx=vcol
            if idx is not None:pp[idx]=move(pp[idx],kind,mc//6,mc%6,vc//6,vc%6,sign)
    return {'kind':kind,'sign':sign,'side':side,'cadence':cadence,'colorLayers':layers,'testedPrefix':len(records),**fit(pairs),'firstConflict':witness}

specs=[]
for kind in ['swap_rows','swap_columns','swap_rows_columns','shift_row_m','shift_row_v','shift_column_m','shift_column_v']:
    for sign in ([1,-1] if kind.startswith('shift') else [1]):
        for side in ['m','v','both']:
            for cadence in ['every_event','last_event_video','first_event_video']:
                for layers in ['shared','own','mcolor','vcolor']:
                    specs.append(dynamic(kind,sign,side,cadence,layers))

out={'sourceSha256':DATA.get('sha256'),'scope':{'eTransform':'One pass, fixed quasigroup table, either orientation; continuous stream or independently chosen leader per video. Necessary deterministic and Latin cancellation constraints only; not a Latin completion search.','eTransformPeriodic':'Same recurrence with distinct quasigroup table chosen by event/video residue modulo 6 or 7. These 48 variants are only necessary-constraint tests: passing sparse constraints is not evidence or a Latin completion proof.','periodic':'Full triplet mapping chosen by event/video residue, periods 2,3,6,7. No learned phase boundaries.','dynamic':'Identity-to-latent coordinate permutations; whole-row/column swaps and separately selected-line unit shifts; M/V/both sides; every event or once at first/last video event; shared or seven color layers. All compare a fixed full-triplet substitution after undoing motion.','unknownColor':'Color-layer models tested on fully known 161-event prefix. Other families omit only constraints involving unknown color.'},'baselineFull':fit([(val(r,'m','triplet'),val(r,'v','triplet'),r['index']) for r in R if val(r,'m','triplet') is not None]),'baselinePrefix':fit([(val(r,'m','triplet'),val(r,'v','triplet'),r['index']) for r in R[:161]]),'eTransform':e,'eTransformPeriodic':e_periodic,'periodicState':periodic,'dynamic':specs}
(P/'arcus_latin_dynamic2_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'eTransformModels':len(e),'eLocallyConsistent':[{'input':x['input'],'output':x['output'],'boundary':x['boundary'],'nConstraints':x['nConstraints']} for x in e if x['locallyConsistent']],'periodic':periodic,'dynamicCount':len(specs),'dynamicExact':[x for x in specs if x['contradictoryKeys']==0],'bestDynamicFull':sorted([x for x in specs if x['testedPrefix']==576],key=lambda x:x['bestFixedMapMatches'],reverse=True)[:3],'bestDynamicPrefix':sorted([x for x in specs if x['testedPrefix']==161],key=lambda x:x['bestFixedMapMatches'],reverse=True)[:3],'baselineFull':out['baselineFull'],'baselinePrefix':out['baselinePrefix']},indent=2))
