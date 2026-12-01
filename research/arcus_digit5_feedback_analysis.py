"""Literal six-digit line settings, followed by observed-event feedback.

This program does not change the transcript.  The shared unknown initial
table is constrained only by determinism, not by a chosen alphabet or text.
Readouts happen before each event's state update.  Each video resets.
"""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
import hashlib
import json
import time

ROOT=Path(__file__).resolve().parent
COLORS='ROYGBIV'
MODES=('triplet_to_triplet','coord_to_coord','triplet_to_coord')
LINES={
 'row':[[r*6+c for c in range(6)] for r in range(6)],
 'column':[[r*6+c for r in range(6)] for c in range(6)],
}
IDENTITY=list(range(36))
SIDE_SIGNS={'M':(1,0),'V':(0,1),'both_same':(1,1),'both_opposite':(1,-1)}

def shift_line(perm,axis,line,amount):
    """perm[physical cell] is its original cell label; move labels forward."""
    amount%=6
    if not amount:return
    cells=LINES[axis][line]
    old=[perm[i] for i in cells]
    for k,i in enumerate(cells):perm[i]=old[(k-amount)%6]

def seed_digits(video,order):
    digits=[int(c)%6 for c in f'{video:06d}']
    return [digits[i] for i in order]

def seeded_permutation(axis,digits,sign):
    p=IDENTITY.copy()
    if sign:
        for line,value in enumerate(digits):shift_line(p,axis,line,sign*value)
    return p

def make_specs():
    orders=[]
    for reverse in (False,True):
        base=list(range(6)) if not reverse else list(reversed(range(6)))
        for roll in range(6):
            orders.append({'reverse':reverse,'roll':roll,'order':[base[(j+roll)%6] for j in range(6)]})
    specs=[]
    for order_id,seed_sign,initial_axis,update_axis,line_source,amount,update_sign,sides in product(
        range(12),(-1,1),('row','column'),('row','column'),
        ('M_column','M_row','V_column','V_row'),
        ('one','title_digit_on_line','M_color_zero','M_color_one','V_color_zero','V_color_one'),
        (-1,1),SIDE_SIGNS):
        specs.append({'id':len(specs),'order_id':order_id,'seed_sign':seed_sign,
          'initial_axis':initial_axis,'update_axis':update_axis,'line_source':line_source,
          'amount':amount,'update_sign':update_sign,'moving_sides':sides})
    return orders,specs

def prepare(records,orders):
    by_video=defaultdict(list)
    for i,r in enumerate(records):
        m,v=r['morse'],r['visual']
        by_video[r['video']].append((i,r['position'],ord(m[0])-65,int(m[1])-1,
          COLORS.index(m[2]) if m[2]in COLORS else -1,ord(v[0])-65,int(v[1])-1,COLORS.index(v[2]),
          r['strictly_supported_for_constraint_tests']))
    digits={}
    init={}
    for oi,order in enumerate(orders):
        for video in range(1,97):
            d=seed_digits(video,order['order']);digits[oi,video]=d
            for axis,sign in product(('row','column'),(-1,1)):
                init[axis,oi,sign,video]=seeded_permutation(axis,d,sign)
    return dict(by_video),digits,init

def normalize(spec,by_video,digits,init):
    xs=[];ys=[];indices=[]
    sm,sv=SIDE_SIGNS[spec['moving_sides']]
    for n,events in by_video.items():
        pm=init[spec['initial_axis'],spec['order_id'],sm*spec['seed_sign'],n].copy() if sm else IDENTITY.copy()
        pv=init[spec['initial_axis'],spec['order_id'],sv*spec['seed_sign'],n].copy() if sv else IDENTITY.copy()
        d=digits[spec['order_id'],n]
        for i,pos,mc,mr,mf,vc,vr,vf,strict in events:
            if strict:
                assert mf>=0
                xs.append(pm[mr*6+mc]*7+mf);ys.append(pv[vr*6+vc]*7+vf);indices.append(i)
            if pos==6:continue
            assert mf>=0
            line={'M_column':mc,'M_row':mr,'V_column':vc,'V_row':vr}[spec['line_source']]
            amount={'one':1,'title_digit_on_line':d[line],'M_color_zero':mf,'M_color_one':mf+1,
                    'V_color_zero':vf,'V_color_one':vf+1}[spec['amount']]*spec['update_sign']
            if sm:shift_line(pm,spec['update_axis'],line,sm*amount)
            if sv:shift_line(pv,spec['update_axis'],line,sv*amount)
    return xs,ys,indices

def project(xs,ys,mode):
    if mode=='triplet_to_triplet':return xs,ys
    if mode=='coord_to_coord':return [x//7 for x in xs],[y//7 for y in ys]
    return xs,[y//7 for y in ys]

def metric(xs,ys,indices,records):
    joint=Counter(zip(xs,ys))
    outputs=defaultdict(list)
    for (x,y),count in joint.items():outputs[x].append((y,count))
    seen={};witness=None;train_seen={};train_conflicts=set()
    for x,y,i in zip(xs,ys,indices):
        if x in seen and seen[x][0]!=y and witness is None:
            first_y,first_i=seen[x]
            witness=[x,first_y,y,first_i,i]
        elif x not in seen:seen[x]=(y,i)
        if records[i]['video']<=48:
            if x in train_seen and train_seen[x]!=y:train_conflicts.add(x)
            elif x not in train_seen:train_seen[x]=y
    return [len(outputs),sum(len(a)>1 for a in outputs.values()),
        len(xs)-sum(max(c for y,c in a) for a in outputs.values()),len(train_conflicts),
        *(witness if witness is not None else [None]*5)]

def describe_witness(row,records):
    key,y1,y2,i1,i2=row[6:11]
    if i1 is None:return None
    return {'normalized_input':key,'normalized_outputs':[y1,y2],
        'first':{k:records[i1][k]for k in('video','position','morse','visual','morse_character_statuses')},
        'second':{k:records[i2][k]for k in('video','position','morse','visual','morse_character_statuses')},
        'record_indices':[i1,i2]}

def main():
    started=time.time()
    source_path=ROOT/'recording_all_validation.json'
    data=json.loads(source_path.read_text());records=data['records']
    assert len(records)==576
    assert sum(r['strictly_supported_for_constraint_tests']for r in records)==563
    assert all(r['strictly_supported_for_constraint_tests']for r in records if r['position']<6)
    orders,specs=make_specs();assert len(specs)==18432
    specification={'scope':'Literal six decimal title digits as line settings, feedback after each event; exact bounded family.',
       'data_sha256':hashlib.sha256(source_path.read_bytes()).hexdigest(),
       'orders':orders,'specifications':specs,'parameter_combinations':len(specs),
       'normalization':'Both arrays store original labels at current physical cells. Full forward movement is composed; lookup is already the inverse to original labels.',
       'unknown_initial_table':'A single shared arbitrary deterministic function after normalization; not one function per video.',
       'update_timing':'Readout before update. Updates after positions1..5 can use the just-observed M andV. No update after position6 is needed; next video resets.',
       'seed_rule':'The six written decimal digits are reduced modulo6 before rotation. No conversion of the whole number to base6.',
       'color_role':'Geometry is common to all7 colors. Full-triplet and projected-coordinate interpretations are tested separately.',
       'direction_plan':'Explicit M->V evaluation for3 projections. V->M entire family rejected analytically by equal modulo6 seed and first-input collision.',
       'not_tested':['Unknown arbitrary line permutations beyond cyclic/reversed title orders','Global uninterrupted state between videos','Multiple rotations per event','Separate geometry per color layer','Arbitrary hidden rotor alphabet or nonlinear stepping','Whole-number base6 conversion']}
    (ROOT/'arcus_digit5_feedback_specification.json').write_text(json.dumps(specification,indent=2)+'\n')
    by_video,digits,init=prepare(records,orders)
    cache={};rows={m:[]for m in MODES};examples={m:[]for m in MODES}
    for spec in specs:
        xs,ys,indices=normalize(spec,by_video,digits,init)
        assert len(xs)==563
        key=hashlib.sha256(bytes(xs)+bytes(ys)).digest()
        if key in cache:
            canonical,metrics=cache[key]
        else:
            canonical=spec['id'];metrics={}
            for mode in MODES:
                a,b=project(xs,ys,mode);metrics[mode]=metric(a,b,indices,records)
            cache[key]=(canonical,metrics)
        for mode in MODES:rows[mode].append([spec['id'],canonical,*metrics[mode]])
        if spec['id']%512==0:
            print(json.dumps({'done':spec['id'],'unique_normalizations':len(cache),'seconds':round(time.time()-started,1)}),flush=True)
    summary={}
    for mode in MODES:
        table=rows[mode]
        minconf=min(r[3]for r in table);best=min(table,key=lambda r:(r[3],r[4],r[0]))
        mixed=next(r for r in table if specs[r[0]]['initial_axis']!=specs[r[0]]['update_axis'] and specs[r[0]]['moving_sides'].startswith('both') and r[3]>0)
        summary[mode]={'tested_parameter_combinations':len(table),'exact_models':sum(r[3]==0 for r in table),
          'exact_on_videos1_to48':sum(r[5]==0 for r in table),'minimum_conflicting_input_keys':minconf,
          'minimum_required_record_removals':min(r[4]for r in table),
          'fewest_conflicts_example':{'spec':specs[best[0]],'metrics_row':best,'witness':describe_witness(best,records)},
          'mixed_axis_both_sides_audit_example':{'spec':specs[mixed[0]],'metrics_row':mixed,'witness':describe_witness(mixed,records)}}
    first=next(r for r in records if r['video']==1 and r['position']==1)
    second=next(r for r in records if r['video']==61 and r['position']==1)
    assert seed_digits(1,list(range(6)))==seed_digits(61,list(range(6)))
    assert first['visual']==second['visual'] and first['morse'][:2]!=second['morse'][:2]
    reverse={'videos':[1,61],'position':1,'seed_mod6':seed_digits(1,list(range(6))),
       'same_visual_input':first['visual'],'different_morse_outputs':[first['morse'],second['morse']],
       'different_morse_coordinates':[first['morse'][:2],second['morse'][:2]],
       'proof':'Identical normalized seed and first visible input imply identical normalized input. Different Morse coordinates remain different under the same permutation. Feedback has not yet occurred. Therefore V->M fixed shared deterministic lookup fails for every listed state specification, also for coordinate targets.',
       'limitation':'Depends on the seed containing only the six title digits reduced modulo6, no extra unreduced video index or global running history.'}
    result={'specification_file':'arcus_digit5_feedback_specification.json','strict_records':563,
      'actual_parameter_normalizations':len(specs),'distinct_normalization_arrays':len(cache),
      'forward_parameter_projection_cases':len(specs)*len(MODES),
      'distinct_forward_score_calculations':len(cache)*len(MODES),
      'reverse_family_proof':reverse,'summary':summary,
      'row_columns':['spec_id','normalization_canonical_spec_id','distinct_input_keys','conflicting_input_keys','minimum_record_removals','conflicting_training_keys_videos1_to48','witness_input','witness_output1','witness_output2','witness_record_index1','witness_record_index2'],
      'rows':rows,'elapsed_seconds':time.time()-started,
      'limitations':specification['not_tested']+['No claim that all stateful or rotor ciphers are impossible.','Coordinate projection changes what the colors are assumed to mean.','The data were known in earlier work; no untouched validation set is claimed.']}
    (ROOT/'arcus_digit5_feedback_results.json').write_text(json.dumps(result,indent=2)+'\n')
    (ROOT/'arcus_digit5_feedback_summary.json').write_text(json.dumps({k:v for k,v in result.items()if k!='rows'},indent=2)+'\n')
    print(json.dumps({'summary':summary,'distinct_normalizations':len(cache),'elapsed_seconds':result['elapsed_seconds']},indent=2),flush=True)

if __name__=='__main__':main()
