#!/usr/bin/env python3
"""Necessary state/update lower bounds; no particular update rule is fitted."""
import collections,itertools,json,pathlib
P=pathlib.Path(__file__).resolve().parent
D=json.loads((P/'arcus_data.json').read_text());R=D['records'];C='ROYGBIV'
def ref(i):return {k:R[i][k] for k in ('index','video','position','morse','visual')}

bounds=[]
for source,target in [('morse','visual'),('visual','morse'),
                      ('morseCoord','visualCoord'),('visualCoord','morseCoord')]:
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    for i,r in enumerate(R):
        if '?' not in r[source] and '?' not in r[target]:groups[r[source]][r[target]].append(i)
    key=max(groups,key=lambda k:len(groups[k]));v=groups[key]
    bounds.append({'source':source,'target':target,'minimum_number_of_fixed_functions':len(v),
                   'witness_input':key,'outputs':[{'value':x,'first':ref(ids[0])} for x,ids in v.items()]})

# A rule in which only selected colors can update the state requires every
# changed-output repeat interval to contain at least one selected color.
# No constraint is imposed by equal outputs: updates may restore a prior state.
# Unknown Morse colors contribute all possible colors to the interval mask;
# this is conservative and does not invent an actual color.
trigger_tests=[]
for source,target in [('morse','visual'),('visual','morse')]:
 for trigger_side in ('morseColor','visualColor'):
  for placement in ('after','before'):
    seen={};intervals=[]
    for j,r in enumerate(R):
        if '?' in r[source] or '?' in r[target]:continue
        key=r[source]
        if key in seen:
            i=seen[key]
            if R[i][target]!=r[target]:
                lo,hi=(i,j) if placement=='after' else (i+1,j+1)
                mask=0;unknown=False
                for t in range(lo,hi):
                    color=R[t][trigger_side]
                    if color not in C:mask|=127;unknown=True
                    else:mask|=1<<C.index(color)
                intervals.append({'first':i,'second':j,'mask':mask,'unknown':unknown})
        seen[key]=j
    acceptable=[mask for mask in range(1,128) if all(mask&x['mask'] for x in intervals)]
    minimum=min(x.bit_count() for x in acceptable)
    singles=[]
    for color in C:
        bit=1<<C.index(color)
        bad=next((x for x in intervals if not bit&x['mask']),None)
        singles.append({'color':color,'possible':bad is None,'counterexample':None if bad is None else
            {'first':ref(bad['first']),'second':ref(bad['second']),
             'intervening_update_colors':''.join(c for k,c in enumerate(C) if bad['mask']&(1<<k))}})
    trigger_tests.append({'source':source,'target':target,'trigger_side':trigger_side,
        'placement':placement,'changed_repeat_intervals':len(intervals),
        'minimum_number_of_trigger_colors':minimum,
        'minimum_trigger_sets':[''.join(c for k,c in enumerate(C) if mask&(1<<k)) for mask in acceptable if mask.bit_count()==minimum],
        'single_color_tests':singles})

out={'source_sha256':D['sha256'],'bounds':bounds,'trigger_tests':trigger_tests,
 'scope':'These are only necessary bounds under directly observed triplet/function state models. Lower bounds do not identify a key or guarantee any viable state machine. Transcript witnesses beyond videos1/7 are not independently media verified.',
 'permutation_bound':'Any family of fixed bijections usable in either direction requires at least max(forward bound,inverse bound) states. This does not apply to non-injective functions or to additional observed inputs beyond the named source.'}
(P/'arcus_state3_constraints_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'bounds':bounds,'trigger_summary':[{k:v for k,v in x.items() if k!='single_color_tests'} for x in trigger_tests]},indent=2))
