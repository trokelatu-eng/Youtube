#!/usr/bin/env python3
"""Check whether color-command models work after dropping color as payload.
Uses exactly the same9528 state rules as arcus_state3_commands.py.
"""
import collections,json,pathlib
import arcus_state3_commands as B
P=pathlib.Path(__file__).resolve().parent
result={};modes=('coord_to_coord','triplet_to_coord')
allrows={mode:[] for mode in modes}
columns=['id','n','distinct_keys','contradictory_keys','inverse_conflicting_outputs',
 'train_contradictory_keys','train_inverse_conflicts','best_retrospective_fit',
 'train_predictable','train_correct','validation_predictable','validation_correct',
 'frozen_predictable','frozen_correct','training_log_score_over_uniform']
tops={mode:[] for mode in modes};bestfit={};minconf={mode:999 for mode in modes}
def project(pairs,mode):return [(a//7 if mode=='coord_to_coord' else a,b//7) for a,b in pairs]
def compact(i,s):
 return [i,s['n'],s['distinct_keys'],s['contradictory_keys'],s['inverse_conflicting_outputs'],
 s['train_contradictory_keys'],s['train_inverse_conflicts'],s['best_retrospective_fit'],
 *s['chronological_last_seen']['train'].values(),*s['chronological_last_seen']['validation'].values(),
 *s['frozen_first72_map_validation'].values(),s['training_log_score_over_uniform']]
for i,spec in enumerate(B.specs):
    raw=B.normalize(spec)
    for mode in modes:
        pairs=project(raw,mode);s=B.score(pairs,alphabet=36)
        row=compact(i,s);allrows[mode].append(row)
        minconf[mode]=min(minconf[mode],s['contradictory_keys'])
        tops[mode].append((s['training_log_score_over_uniform'],i,s))
        if mode not in bestfit or s['best_retrospective_fit']>bestfit[mode][1]['best_retrospective_fit']:
            bestfit[mode]=(i,s)
for mode in modes:
    ranked=sorted(tops[mode],key=lambda t:t[0],reverse=True)[:12]
    enriched=[]
    for sc,i,s in ranked:
        enriched.append({'id':i,'spec':B.specs[i],**B.score(project(B.normalize(B.specs[i]),mode),True,36)})
    baseline=B.score(project(B.normalize(None),mode),True,36)
    result[mode]={'baseline':baseline,'minimum_contradictory_keys':minconf[mode],
       'exact_functions':sum(row[3]==0 for row in allrows[mode]),
       'exact_training_functions':sum(row[5]==0 for row in allrows[mode]),
       'exact_training_permutations':sum(row[5]==0 and row[6]==0 for row in allrows[mode]) if mode=='coord_to_coord' else None,
       'best_retrospective_fit':{'id':bestfit[mode][0],**bestfit[mode][1]},
       'top_by_first72_training_score':enriched,'row_columns':columns,'rows':allrows[mode]}
out={'source_sha256':B.DATA['sha256'],'prefix_events':B.PREFIX,'model_count_per_projection':len(B.specs),
 'scope':'Same state rules, but colors may be update commands rather than payload. Coordinate->coordinate ignores normalized color on both sides; triplet->coordinate keeps the normalized input color as a table-selection key. Whole-alphabet injectivity is not required for triplet->coordinate.',
 'specification_source':'arcus_state3_commands.py and arcus_state3_commands_results.json (same model ids)',
 'selection_note':'Top models ranked only using first72-event prequential score; validation73..161. Previously viewed data, so not a pristine holdout. Necessary exact consistency remains the decisive test.',
 'results':result}
(P/'arcus_state3_projections_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({mode:{k:v for k,v in x.items() if k not in ('rows','row_columns','top_by_first72_training_score')} for mode,x in result.items()},indent=2))
