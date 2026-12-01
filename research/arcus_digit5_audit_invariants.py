"""Independent invariant audit for six line settings on a6x6 grid.

No model-fitting library or helpers from the clock/feedback agents are used.
The main witnesses use only ordinary-identified positions1..5, avoiding every
terminal-colour qualification in the media audit.
"""
from pathlib import Path
from collections import defaultdict
import hashlib
import json

ROOT=Path(__file__).resolve().parent
source=ROOT/'recording_all_validation.json'
data=json.loads(source.read_text())
allrows=data['records']
rows=[r for r in allrows if r['position']<6]
assert len(rows)==480
assert all(r['morse_character_statuses']==['identified']*3 for r in rows)

def concise(r):
    return {k:r[k] for k in ('video','position','morse','visual')}

def axis_colour(s,movement):
    return s[0 if movement=='columns' else 1]+s[2]

def capacity_case(src,dst,input_movement,output_movement):
    groups=defaultdict(dict)
    first_witness=None
    for r in rows:
        g=axis_colour(r[src],input_movement)
        h=axis_colour(r[dst],output_movement)
        groups[g].setdefault(h,concise(r))
        if first_witness is None and len(groups[g])==7:
            first_witness={'input_invariant':g,
                'different_output_invariants':list(groups[g]),
                'records':list(groups[g].values())}
    group=max(groups,key=lambda g:len(groups[g]))
    result={'direction':src+'->'+dst,'input_movement':input_movement,
        'output_movement':output_movement,'input_fibre_size':6,
        'maximum_allowed_output_invariant_count':6,
        'observed_maximum_output_invariant_count':len(groups[group]),
        'maximising_input_invariant':group,
        'first_seven_class_witness':first_witness,
        'all_group_class_counts':{g:len(v)for g,v in sorted(groups.items())},
        'exact_model_possible':first_witness is None}
    assert first_witness is not None
    assert len(set(first_witness['different_output_invariants']))==7
    assert len({axis_colour(r[src],input_movement) for r in first_witness['records']})==1
    assert len({axis_colour(r[dst],output_movement) for r in first_witness['records']})==7
    return result

two_sided=[capacity_case(src,dst,ia,oa)
    for src,dst in [('morse','visual'),('visual','morse')]
    for ia in ['columns','rows']for oa in ['columns','rows']]

one_sided=[]
for src,dst in [('morse','visual'),('visual','morse')]:
    # Arbitrary spatial output movements preserve its colour. Exact input
    # maps to a fixed latent output, so its observed colour must stay fixed.
    out_groups=defaultdict(dict); witness=None
    for r in rows:
        out_groups[r[src]].setdefault(r[dst][2],concise(r))
        if witness is None and len(out_groups[r[src]])>1:
            witness=list(out_groups[r[src]].values())[:2]
    assert witness is not None
    one_sided.append({'direction':src+'->'+dst,'moving_side':'output_only',
        'permitted_movement':'Any spatial permutation, including mixed rows/columns, preserving colour.',
        'bound':'For one exact input, output colour is invariant.',
        'witness':witness,'exact_model_possible':False})
    # Arbitrary spatial input movements leave its colour unchanged. There are
    # only36 latent input cells of that colour, hence at most36 exact outputs.
    inp_groups=defaultdict(dict); witness=None
    for r in rows:
        inp_groups[r[src][2]].setdefault(r[dst],concise(r))
        if witness is None and len(inp_groups[r[src][2]])==37:
            witness={'input_colour':r[src][2],'records':list(inp_groups[r[src][2]].values())}
    assert witness is not None
    best=max(inp_groups,key=lambda g:len(inp_groups[g]))
    one_sided.append({'direction':src+'->'+dst,'moving_side':'input_only',
        'permitted_movement':'Any spatial permutation, including mixed rows/columns, preserving colour.',
        'input_fibre_size':36,'observed_maximum_exact_outputs':len(inp_groups[best]),
        'maximising_input_colour':best,'first37_output_witness':witness,
        'exact_model_possible':False})

def seed(n,mode):
    ds=[int(c) for c in f'{n:06d}']
    return tuple(d%6 for d in ds) if mode=='mod6' else tuple(0 if d==0 else (d-1)%6 for d in ds)

seed_checks=[]
by_video=defaultdict(dict)
for r in rows:by_video[r['video']][r['position']]=r
for mode in ['mod6','one_based_zero_idle']:
    for src,dst in [('morse','visual'),('visual','morse')]:
        for key_type in ['current_input','complete_input_prefix']:
            buckets=defaultdict(dict); duplicate_keys=set(); witnesses=[]
            for r in rows:
                inputs=tuple(by_video[r['video']][p][src] for p in range(1,r['position']+1))
                chosen=r[src] if key_type=='current_input' else inputs
                key=(seed(r['video'],mode),r['position'],chosen)
                if key in buckets:duplicate_keys.add(key)
                buckets[key].setdefault(r[dst],concise(r))
            for key,outputs in buckets.items():
                if len(outputs)>1:
                    witnesses.append({'seed':list(key[0]),'position':key[1],
                        'input':key[2],'records':list(outputs.values())})
            seed_checks.append({'mode':mode,'direction':src+'->'+dst,
                'state_information':key_type,'duplicate_keys':len(duplicate_keys),
                'contradictory_keys':len(witnesses),'witnesses':witnesses})

out={
    'source':source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'scope':{'records':480,'positions':[1,2,3,4,5],
        'all_characters_ordinary_identified':True,
        'pairing':'Ordinal image phase and Morse group. Other cross-event pairing is not covered.',
        'base_map':'One unknown deterministic map F common to all videos. F need not be bijective.',
        'equation':'B_i^{-1}(V_i)=F(A_i^{-1}(M_i))',
        'state_freedom':'Line-local permutations may have arbitrary title/time/history/colour-dependent amounts; each preserves the stated line coordinate and colour.',
        'colour_role':'Colours are preserved by spatial movement and remain part of the symbols passed to the fixed base map.'},
    'proof':'Each input invariant class contains six latent addresses. A fixed function has at most six images from those addresses. Output-normalisation leaves the output invariant unchanged, so at most six distinct output invariant classes are observable. Seven observed classes contradict the model.',
    'two_sided_line_invariants':two_sided,'one_sided_spatial_invariants':one_sided,
    'independent_seed_collision_check':seed_checks,
    'limitations':[
        'Mixed row and column motion on both sides need not preserve a line coordinate and is not excluded by the six-address argument.',
        'Changing colour labels or a larger hidden state inside F are outside the colour-preserving fixed-map model.',
        'A different base map for each video is not covered by the cross-video capacity argument.',
        'Coordinate-only or two-input output models need not obey the triplet invariant.',
        'Seed collisions apply only when the reduced six settings are the full reset state; retaining the full video number, raw digit values or completed-turn counters adds information.',
        'Repeated current-input collisions exclude clock-only states; repeated complete input prefixes are required to exclude arbitrary deterministic feedback states.'
    ]}
(ROOT/'arcus_digit5_audit_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'records':len(rows),'two_sided':[{k:v for k,v in c.items()if k in ['direction','input_movement','output_movement','observed_maximum_output_invariant_count','exact_model_possible']}for c in two_sided],
    'seed_checks':[{k:v for k,v in c.items()if k!='witnesses'}for c in seed_checks]},indent=2))
