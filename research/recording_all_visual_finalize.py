"""Post-extraction validation, observed-colour checks and full visual report."""
from collections import Counter,defaultdict
from pathlib import Path
import json, hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'recording_all_visual_work'
independent=json.loads((ROOT/'recording_all_visual_title_alignment_independent.json').read_text())
assert independent['source_count']==6
source=json.loads((ROOT/'arcus_data.json').read_text())
expected={(r['video'],r['position']):r['visual'] for r in source['records']}
COLORS=list('ROYGBIV')
PALETTE=np.array([[255,0,0],[255,165,0],[255,255,0],[0,128,0],[0,0,255],[75,0,130],[148,0,211]],float)
PALETTE/=PALETTE.max(axis=1)[:,None]

def read_crop(frame,radius,threshold):
 vals=[]
 for row in range(6):
  for col in range(6):
   x=round((col+.5)*224/6);y=round((row+.5)*224/6)
   rgb=np.median(frame[y-radius:y+radius+1,x-radius:x+radius+1],axis=(0,1))
   if rgb.max()>30 and rgb.max()-rgb.min()>threshold:
    dist=np.linalg.norm(PALETTE-rgb/rgb.max(),axis=1)
    vals.append(chr(65+col)+str(row+1)+COLORS[np.argmin(dist)])
 return vals[0] if len(vals)==1 else None

colour_samples=defaultdict(list);mismatches=[];variants=[];records=[];numbers=[];cadences=[]
for f in independent['files']:
 key=Path(f['source_filename']).stem.split(' ')[-1]
 traces=json.loads((WORK/(key+'_traces.json')).read_text())
 frames=np.load(WORK/(key+'_reps.npz'))['frames']
 for b in f['blocks']:
  if not b['complete_play_candidate']:continue
  numbers.append(b['video'])
  starts=[]
  for p in b['positions']:
   symbol=p['symbol']; observed=expected[(b['video'],p['position'])]
   match=symbol==observed
   if not match:mismatches.append({'video':b['video'],'position':p['position'],'read':symbol,'transcript':observed})
   ss=[x for x in traces if abs(x['t']-p['sampling_center_s'])<=.19 and x['symbol']==symbol]
   norm=[]
   for x in ss:
    rgb=np.array(x['detail']['rgb']);norm.append((rgb/rgb.max()).tolist())
   colour_samples[symbol[-1]].extend(norm)
   crop=frames[p['event']['evidence_frame_index']]
   checks=[{'patch_radius':radius,'chroma_threshold':threshold,'read':read_crop(crop,radius,threshold)} for radius in (2,4,6) for threshold in (20,35,45)]
   ok=all(x['read']==symbol for x in checks)
   if not ok:variants.append({'video':b['video'],'position':p['position'],'original':symbol,'checks':checks})
   starts.append(p['event']['first_s'])
   records.append({'file_index':f['file_index'],'source_filename':f['source_filename'],'block':b['block'],'video':b['video'],'position':p['position'],'visual':symbol,'sample_center_s':p['sampling_center_s'],'samples_used':len(ss),'normalised_rgb_samples':norm,'median_normalised_rgb':np.median(norm,axis=0).tolist(),'first_event_rgb':p['event']['first_detail']['rgb'],'first_event_palette_margin':p['event']['first_detail']['margin'],'event_first_s':p['event']['first_s'],'event_last_s':p['event']['last_s'],'transcript_visual':observed,'matches_transcript':match,'all9_patch_threshold_checks_agree':ok})
  # Ignore first thumbnail onset; internal starts are genuine phase changes.
  cadences.extend(float(x) for x in np.diff(starts[1:]))
assert sorted(numbers)==list(range(1,97))
assert len(records)==576
stats={}
for c in COLORS:
 a=np.array(colour_samples[c]);stats[c]={'samples':len(a),'median_normalised_rgb':np.median(a,axis=0).tolist(),'min_normalised_rgb':a.min(axis=0).tolist(),'max_normalised_rgb':a.max(axis=0).tolist(),'visual_event_count':sum(r['visual'].endswith(c) for r in records)}
out={'summary':{'files':6,'full_videos':96,'video_numbers':numbers,'unique_full_video_numbers':96,'extra_partial_play':{'file_index':4,'video':59,'block':13,'start_s':127.773,'end_s':128.142,'first_visual':'F3Y','description':'Brief earlier opening of59 before the full play of58; full59 follows afterward.'},'visual_triplets':576,'matches_transcript':sum(r['matches_transcript'] for r in records),'mismatches':mismatches,'unknown_visual_triplets':sum(r['visual'] is None for r in records),'literal_titles':'All96 titles read as Arcus Grid followed by exactly6 decimal digits, 000001 through000096, with leading zeros.','all_titles_manually_checked':True,'all_six_evidence_sheets_manually_checked':True,'all9_patch_threshold_checks_agree':not variants,'patch_threshold_disagreements':variants},'method':'Algorithmic title OCR and colour/cell extraction did not read community transcript. Independently measured audio onsets served only to locate play windows and phase centres. All six title/grid evidence sheets were then visually reviewed. Human reviewers already knew some earlier transcript values, especially1/7/20/27 and the28 target; no claim of complete human blinding. This final stage alone compares to arcus_data.json.','independent_files':['recording_all_visual_independent.json','recording_all_visual_title_alignment_independent.json'],'colour_statistics':stats,'indigo_violet_separation':{'quantity':'red / blue in max-normalised central colour samples','indigo_range':[stats['I']['min_normalised_rgb'][0],stats['I']['max_normalised_rgb'][0]],'violet_range':[stats['V']['min_normalised_rgb'][0],stats['V']['max_normalised_rgb'][0]],'gap':stats['V']['min_normalised_rgb'][0]-stats['I']['max_normalised_rgb'][0]},'internal_phase_start_spacing_s':{'count':len(cadences),'minimum':min(cadences),'maximum':max(cadences),'median':float(np.median(cadences)),'note':'Based on10fps samples; the first onset is excluded because thumbnails can predate play. Not an exact audiovisual synchronisation measurement.'},'records':records,'source_files':[{'file_index':f['file_index'],'source_filename':f['source_filename'],'source_sha256':f['source_sha256'],'evidence_file':f['evidence_file']} for f in independent['files']]}
(ROOT/'recording_all_visual_analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'summary':out['summary'],'colour_statistics':stats,'indigo_violet_separation':out['indigo_violet_separation'],'internal_phase_start_spacing_s':out['internal_phase_start_spacing_s']},indent=2))
