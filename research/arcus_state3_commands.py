#!/usr/bin/env python3
"""Bounded color-command state models, independently of any plaintext guess.

Input: 161-event fully known prefix before V27P6's unknown Morse color.
All models keep permutations of the 6 x 6 x 7 observed address set. They
normalize both observations, then require ONE fixed initial substitution.
The unknown initial substitution is not forced to any alphabet or text.

After-event updates may use current M and V, which are past observations
at the next prediction. Before-event updates may use current M ONLY.
Consequently normalized input lookup never uses the current target value.
"""
import collections, itertools, json, math, pathlib, time

P=pathlib.Path(__file__).resolve().parent
DATA=json.loads((P/'arcus_data.json').read_text())
RAW=DATA['records']; C='ROYGBIV'; N=252; SPLIT=72
PREFIX=next(i for i,r in enumerate(RAW) if r['morseColor'] not in C)
assert PREFIX==161
R=[]
for raw in RAW[:PREFIX]:
    def enc(s):return (ord(s[0])-65,int(s[1])-1,C.index(s[2]))
    m,v=enc(raw['morse']),enc(raw['visual'])
    R.append({'m':m,'v':v,'mi':(m[0]*6+m[1])*7+m[2],
              'vi':(v[0]*6+v[1])*7+v[2], 'position':raw['position']})

def ident():return list(range(N))
TRANSLATIONS={delta:[((((i//7//6-delta[0])%6)*6+(i//7%6-delta[1])%6)*7+(i%7-delta[2])%7) for i in range(N)]
              for delta in itertools.product((-1,0,1),repeat=3)}
def ref(i):
    r=RAW[i]
    return {k:r[k] for k in ('index','video','position','morse','visual')}

def transform(p, r, s):
    """p[physical address] = original latent label at that address."""
    q=r[s['point']];color=r[s['color']][2]
    if s['family']=='color_sized_line':
        delta=s['amounts'][color]
        if not delta:return
        layers=range(7) if s['layer']=='shared' else (r[s['layer']][2],)
        if s['axis']=='row':
            for c in layers:
                ix=[(x*6+q[1])*7+c for x in range(6)]
                old=[p[j] for j in ix]
                for x,j in enumerate(ix):p[j]=old[(x-delta)%6]
        else:
            for c in layers:
                ix=[(q[0]*6+y)*7+c for y in range(6)]
                old=[p[j] for j in ix]
                for y,j in enumerate(ix):p[j]=old[(y-delta)%6]
    elif s['family']=='bitmask_translation':
        delta=[0,0,0]
        for bit,axis in enumerate(s['axis_order']):
            if (color+1)&(1<<bit):delta[axis]=s['signs'][bit]
        p[:]=[p[i] for i in TRANSLATIONS[tuple(delta)]]
    else:
        axis,sign=s['commands'][color]
        if axis<0:return
        qq=list(q);qq[axis]=(qq[axis]+sign)%(7 if axis==2 else 6)
        a=(q[0]*6+q[1])*7+q[2];b=(qq[0]*6+qq[1])*7+qq[2]
        p[a],p[b]=p[b],p[a]

def active(s,r):return s['cadence']=='event' or r['position']==6
def update(pm,pv,r,s):
    if not active(s,r):return
    if s['side'] in ('m','both'):transform(pm,r,s)
    if s['side'] in ('v','both'):transform(pv,r,s)

def normalize(s, records=R):
    pm,pv=ident(),ident();pairs=[]
    for r in records:
        if s and s['placement']=='before':update(pm,pv,r,s)
        pairs.append((pm[r['mi']],pv[r['vi']]))
        if s and s['placement']=='after':update(pm,pv,r,s)
    assert len(set(pm))==N and len(set(pv))==N
    return pairs

def score(pairs, witnesses=False, alphabet=N):
    by=collections.defaultdict(collections.Counter)
    inverse=collections.defaultdict(set);last={};first={};frozen={}
    counts={'train':{'predictable':0,'correct':0},
            'validation':{'predictable':0,'correct':0}}
    freeze={'predictable':0,'correct':0}
    first_conflict=None;first_inv=None;inv_first={}
    for i,(a,b) in enumerate(pairs):
        segment='train' if i<SPLIT else 'validation'
        if a in last:
            counts[segment]['predictable']+=1
            counts[segment]['correct']+=last[a]==b
        if a in first and first[a][0]!=b and first_conflict is None:
            first_conflict={'first':ref(first[a][1]),'second':ref(i),
                            'latent_input':a,'outputs':[first[a][0],b]}
        if b in inv_first and inv_first[b][0]!=a and first_inv is None:
            first_inv={'first':ref(inv_first[b][1]),'second':ref(i),
                       'latent_output':b,'inputs':[inv_first[b][0],a]}
        first.setdefault(a,(b,i));inv_first.setdefault(b,(a,i))
        last[a]=b;by[a][b]+=1;inverse[b].add(a)
        if i<SPLIT:frozen.setdefault(a,b)
        elif a in frozen:
            freeze['predictable']+=1;freeze['correct']+=frozen[a]==b
    trainpairs=pairs[:SPLIT];trainmap=collections.defaultdict(set)
    traininverse=collections.defaultdict(set)
    for a,b in trainpairs:trainmap[a].add(b);traininverse[b].add(a)
    traincontr=sum(len(v)>1 for v in trainmap.values())
    traininv=sum(len(v)>1 for v in traininverse.values())
    result={'n':len(pairs),'distinct_keys':len(by),
            'contradictory_keys':sum(len(v)>1 for v in by.values()),
            'inverse_conflicting_outputs':sum(len(v)>1 for v in inverse.values()),
            'best_retrospective_fit':sum(max(v.values()) for v in by.values()),
            'train_contradictory_keys':traincontr,'train_inverse_conflicts':traininv,
            'chronological_last_seen':counts,'frozen_first72_map_validation':freeze}
    t=counts['train'];right=t['correct'];wrong=t['predictable']-right
    # Predeclared score relative to uniform: 99% at the previous output,
    # otherwise 1% distributed among the other251 outputs. Novel keys uniform.
    result['training_log_score_over_uniform']=right*math.log(.99*alphabet)+wrong*math.log(.01*alphabet/(alphabet-1))
    if witnesses:result.update(first_function_conflict=first_conflict,first_inverse_conflict=first_inv)
    return result

specs=[]
# Palette coding is restricted to cyclic starts and direction in ROYGBIV.
# 0..6 vs1..7 are the two natural numbering conventions, reduced modulo6.
amount_palettes=[]
for origin,direction,base in itertools.product(range(7),(1,-1),(0,1)):
    amounts=tuple(((direction*c+origin)%7+base)%6 for c in range(7))
    amount_palettes.append({'origin':origin,'direction':direction,'base':base,'amounts':amounts})
for pal,axis,point,color,layer,side,cadence in itertools.product(
        amount_palettes,('row','column'),('m','v'),('m','v'),
        ('shared','m','v'),('m','v','both'),('event','video_last')):
    s={'family':'color_sized_line',**pal,'axis':axis,'point':point,
       'color':color,'layer':layer,'side':side,'cadence':cadence,'placement':'after'}
    specs.append(s)
    if point==color=='m' and layer in ('shared','m'):
        specs.append({**s,'placement':'before'})

# Seven commands: idle,+axis1,+axis2,+axis3,-axis1,-axis2,-axis3.
# All six axis orders, rainbow origins and rainbow directions. No arbitrary7!
# color-to-command mapping or invented command sequence is fitted.
command_palettes=[]
for order,origin,direction in itertools.product(itertools.permutations(range(3)),range(7),(1,-1)):
    commands=[(-1,0)]+[(a,1) for a in order]+[(a,-1) for a in order]
    commands=tuple(commands[(direction*c+origin)%7] for c in range(7))
    command_palettes.append({'axis_order':order,'origin':origin,
                             'direction':direction,'commands':commands})
for pal,point,color,side,cadence in itertools.product(
        command_palettes,('m','v'),('m','v'),('m','v','both'),('event','video_last')):
    s={'family':'seven_neighbor_commands',**pal,'point':point,'color':color,
       'side':side,'cadence':cadence,'placement':'after'}
    specs.append(s)
    if point==color=='m':specs.append({**s,'placement':'before'})

# Targeted follow-up of the observed O/Y,G/B,I/V pairing. R is fixed as idle;
# each observed pair is an opposing direction on one address axis. No cyclic
# recoloring or alternate pairing is fitted in this additional family.
for order,signs in itertools.product(itertools.permutations(range(3)),itertools.product((1,-1),repeat=3)):
    commands=[(-1,0)]
    for axis,sign in zip(order,signs):commands.extend(((axis,sign),(axis,-sign)))
    for point,color,side,cadence in itertools.product(('m','v'),('m','v'),('m','v','both'),('event','video_last')):
        s={'family':'paired_neighbor_commands','axis_order':order,'signs':signs,
           'commands':commands,'point':point,'color':color,'side':side,
           'cadence':cadence,'placement':'after'}
        specs.append(s)
        if point==color=='m':specs.append({**s,'placement':'before'})

# A distinct literal bit-control model: ROYGBIV=1..7 selects the nonempty
# subsets of three axis translations. Bit0 differs within the observed pairs.
for order,signs,color,side,cadence in itertools.product(itertools.permutations(range(3)),
        itertools.product((1,-1),repeat=3),('m','v'),('m','v','both'),('event','video_last')):
    s={'family':'bitmask_translation','axis_order':order,'signs':signs,'point':'m',
       'color':color,'side':side,'cadence':cadence,'placement':'after'}
    specs.append(s)
    if color=='m':specs.append({**s,'placement':'before'})

# Check a directly specified row move against its expected six addresses.
check=ident();r=R[0];s={'family':'color_sized_line','amounts':[1]*7,
        'point':'m','color':'m','layer':'shared','axis':'row'}
transform(check,r,s)
for x in range(6):
    for c in range(7):assert check[(x*6+r['m'][1])*7+c]==(((x-1)%6)*6+r['m'][1])*7+c

def main():
    started=time.time();results=[]
    for i,s in enumerate(specs):
        result=score(normalize(s));results.append({'id':i,'spec':s,**result})

    baseline=score(normalize(None),True)
    train_rank=sorted(results,key=lambda x:(x['training_log_score_over_uniform'],
                      x['chronological_last_seen']['train']['correct']),reverse=True)
    top=train_rank[:12]
    for x in top:x.update(score(normalize(x['spec']),True))
    best_by_fit=max(results,key=lambda x:x['best_retrospective_fit'])
    best_by_correct=max(results,key=lambda x:sum(y['correct'] for y in x['chronological_last_seen'].values()))
    summary={'model_count':len(specs),'families':dict(collections.Counter(x['family'] for x in specs)),
        'exact_function_models':sum(x['contradictory_keys']==0 for x in results),
        'exact_permutation_models':sum(x['contradictory_keys']==0 and x['inverse_conflicting_outputs']==0 for x in results),
        'exact_training_permutations':sum(x['train_contradictory_keys']==0 and x['train_inverse_conflicts']==0 for x in results),
        'best_retrospective':best_by_fit,'best_chronological_count':best_by_correct,
        'top_by_training_score':top,'baseline':baseline,'runtime_seconds':time.time()-started}
    out={'source_sha256':DATA['sha256'],'prefix_events':PREFIX,'training_events':SPLIT,
        'scope':'Explicit sparse color-command state updates followed by fixed252-symbol permutation; necessary function/injectivity constraints. No plaintext search.',
        'unknown_handling':'Stop before first unknown Morse color, so no state update is silently omitted. Every model already contradictory in this prefix is impossible on the full transcript under these rules.',
        'prediction_note':'All lookup states depend only on previous observations, or current Morse for before-event variants. Chronological last-seen is descriptive when a fixed-table contradiction exists; the separately reported frozen map uses only first72 events.',
        'selection_note':'Models ranked by fixed prequential score on first72 events only; validation events73..161 are not used in that ranking. Both intervals have been inspected in prior research, so this is not a pristine held-out data set.',
        'summary':summary,'results':results}
    (P/'arcus_state3_commands_results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
