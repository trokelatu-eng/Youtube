"""Necessary-condition proof for six title digits used as clock-only settings.

No large parameter scan is performed: equal complete initial state, equal
phase and equal current input must have equal output in every deterministic
clock-only model of the stated class. All witnesses come from the separate
full-recording validation. No transcript values fill uncertain colours.
"""
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'recording_all_validation.json'
data = json.loads(SOURCE.read_text())
all_rows = data['records']
rows = [r for r in all_rows if r['strictly_supported_for_constraint_tests']]
assert len(rows) == 563
ordinary = [r for r in rows if all(s == 'identified' for s in r['morse_character_statuses'])]
assert len(ordinary) == 557

def seed(video, convention):
    ds = tuple(int(d) for d in f'{video:06d}')
    if convention == 'rotation_counts_mod6':
        return tuple(d % 6 for d in ds)
    if convention == 'one_based_nonzero_zero_idle':
        return tuple(0 if d == 0 else (d - 1) % 6 for d in ds)
    raise ValueError(convention)

def ref(r):
    return {k: r[k] for k in ['video', 'title_number', 'position', 'morse', 'visual',
        'morse_character_statuses', 'strictly_supported_for_constraint_tests',
        'source_filename', 'source_sha256', 'image_sample_s', 'morse_start_s', 'morse_end_s']}

def mapping_values(r, direction, projection):
    a,b = (r['morse'], r['visual']) if direction == 'morse_to_visual' else (r['visual'], r['morse'])
    if projection == 'coordinates_to_coordinates': return a[:2],b[:2]
    if projection == 'triplet_to_coordinates': return a,b[:2]
    return a,b

def necessary_check(input_rows, convention, direction, projection):
    groups = defaultdict(lambda: defaultdict(list))
    for r in input_rows:
        a,b = mapping_values(r,direction,projection)
        groups[(seed(r['video'],convention),r['position'],a)][b].append(r)
    witnesses = []
    for (s,p,a),outputs in sorted(groups.items()):
        if len(outputs) < 2: continue
        ordered = sorted(outputs.items(),key=lambda z:(z[1][0]['video'],z[0]))
        left,right = ordered[:2]
        witnesses.append({'seed':s,'position':p,'input':a,
            'distinct_outputs':sorted(outputs),
            'first':ref(left[1][0]),'second':ref(right[1][0]),
            'both_witnesses_ordinary_identified':all(x=='identified' for r in [left[1][0],right[1][0]] for x in r['morse_character_statuses'])})
    return {'convention':convention,'direction':direction,'projection':projection,
        'records':len(input_rows),'distinct_condition_keys':len(groups),
        'contradictory_condition_keys':len(witnesses),'exact_function_possible':not witnesses,
        'witnesses':witnesses}

checks=[]
for convention in ['rotation_counts_mod6','one_based_nonzero_zero_idle']:
    for direction in ['morse_to_visual','visual_to_morse']:
        for projection in ['triplet_to_triplet','triplet_to_coordinates','coordinates_to_coordinates']:
            checks.append(necessary_check(rows,convention,direction,projection))
assert all(not q['exact_function_possible'] for q in checks)
ordinary_checks=[]
for q in checks:
    z=necessary_check(ordinary,q['convention'],q['direction'],q['projection'])
    ordinary_checks.append({k:v for k,v in z.items() if k!='witnesses'})
assert all(not q['exact_function_possible'] for q in ordinary_checks)

def chosen_witness(convention,v1,v2,p):
    a=next(r for r in rows if r['video']==v1 and r['position']==p)
    b=next(r for r in rows if r['video']==v2 and r['position']==p)
    assert seed(v1,convention)==seed(v2,convention)
    assert a['morse']==b['morse'] and a['visual']!=b['visual']
    assert all(x=='identified' for r in [a,b] for x in r['morse_character_statuses'])
    return {'convention':convention,'seed':seed(v1,convention),'phase':p,
        'morse_input':a['morse'],'first':ref(a),'second':ref(b),
        'prior_morse_histories':[[r['morse']for r in all_rows if r['video']==v and r['position']<p]for v in [v1,v2]],
        'feedback_scope':'At phase1 no within-video prior-input or prior-output feedback exists, assuming independent reset from the stated seed.' if p==1 else 'Different earlier inputs can lead to different history-dependent states; this witness does not exclude such feedback.'}

main=chosen_witness('rotation_counts_mod6',4,64,3)
alternative=chosen_witness('one_based_nonzero_zero_idle',20,81,1)
alternative_later=chosen_witness('one_based_nonzero_zero_idle',40,47,3)
spec={
    'user_hypothesis':'Six written title digits set six row/column states of a6x6 grid; the six event positions provide a clock.',
    'literal_decimal_digits':True,
    'conventions':{
      'rotation_counts_mod6':'Each written digit is a number of circular rotations; only d modulo6 is retained in the complete starting state.',
      'one_based_nonzero_zero_idle':'Explicit alternative:0 means no displacement; positive d means position(d-1)mod6. This is a separate assumption, not forced by the clue.'},
    'necessary_form':'output = F_K(seed_vector, position, current_input), with a single fixed global key K permitted and no additional varying state.',
    'planned_clock_formulas_logically_covered':['S_j(t)=d_j','S_j(t)=d_j+t','S_j(t)=d_j-t','S_j(t)=t*d_j','S_j(t)=(t+1)*d_j','S_j(t)=d_(j+t mod6)','S_j(t)=d_(j-t mod6)'],
    'phase_definition':'t=position-1; all six line states interpreted modulo6.',
    'geometries_logically_covered':['Column rotations','Row rotations','Any deterministic sequence or composition of both axes','Any fixed reassignment/reversal of the six seed components','Movement on the Morse side, visual side, or both, followed by any common fixed ground table'],
    'explicit_clock_parameter_scan_performed':False,
    'reason_not_scanned':'Equal seed/phase/input is a necessary equality for every member; verified contradictory outputs reject the whole stated class without enumerating geometries.',
    'limits':['The reduced six-vector must be the complete changing initialization; unwrapped digits, winding counters, a second key derived from the full video number, and randomness are outside the claim.',
      'History-dependent updates are not clock-only and remain outside the main modulo6 witness.',
      'For the one-based alternative the phase1 witness also rejects subsequent within-video feedback as a repair, under independent reset and no other varying initialization.',
      'A joint two-channel operation with both current Morse and current visual values as inputs is a different model.',
      'No universal rejection of rotor or stream ciphers is claimed.']}
(ROOT/'arcus_digit5_clock_spec.json').write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
out={'created_utc':datetime.now(timezone.utc).isoformat(),'source':SOURCE.name,
    'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'raw_csv_sha256':hashlib.sha256((ROOT/'arcus_source.csv').read_bytes()).hexdigest(),
    'strict_records':len(rows),'ordinary_identified_records':len(ordinary),
    'necessary_condition_checks':len(checks),'explicit_parameter_scan_performed':False,
    'main_mod6_witness':main,'one_based_first_event_witness':alternative,
    'one_based_later_witness':alternative_later,
    'checks':checks,'ordinary_identified_only_check_summaries':ordinary_checks,
    'specification':spec}
(ROOT/'arcus_digit5_clock_results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'strict_records':len(rows),'ordinary_records':len(ordinary),'condition_checks':len(checks),
    'contradictions':[{'convention':q['convention'],'direction':q['direction'],'projection':q['projection'],'keys':q['contradictory_condition_keys']}for q in checks],
    'main_witness':[main['first']['video'],main['second']['video']],
    'alternative_first_event_witness':[alternative['first']['video'],alternative['second']['video']],
    'parameter_scan_performed':False},indent=2))
