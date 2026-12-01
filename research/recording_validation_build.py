from pathlib import Path
import json, hashlib, sys
root=Path(__file__).resolve().parent
source=Path(sys.argv[1]) if len(sys.argv)>1 else root/'upload'/'ScreenRecording_11-30-2026 19-55-19_1.mp4'
audio=json.loads((root/'recording_audio_analysis.json').read_text())
visual=json.loads((root/'recording_visual_events.json').read_text())
dataset=json.loads((root/'arcus_data.json').read_text())
assert len(audio['blocks'])==2 and len(visual['events'])==12
checks=[]
for block,video in enumerate((1,7)):
 groups=audio['blocks'][block]['groups']
 assert len(groups)==6
 for p,g in enumerate(groups):
  v=visual['events'][6*block+p]
  original=next(r for r in dataset['records'] if r['video']==video and r['position']==p+1)
  checks.append({'video':video,'position':p+1,'visualVerified':v['symbol'],'morseVerified':g['text'],'visualMatchesTranscript':v['symbol']==original['visual'],'morseMatchesTranscript':g['text']==original['morse'],'visualObservedSeconds':[v['first'],v['last']],'morseSeconds':[g['start_s'],g['end_s']]})
assert all(c['visualMatchesTranscript'] and c['morseMatchesTranscript'] for c in checks)
result={'date':'2026-11-30','source':{'filename':source.name,'library_file_id':'libfile_fde3_f-deface68e9f081919539a09ab9507380_d403610a66ec8191a7470834ef566028','bytes':source.stat().st_size,'sha256':hashlib.sha256(source.read_bytes()).hexdigest()},'videosConfirmedByVisibleTitle':[1,7],'pairing':'Ordinal pairing of six visual phases and six Morse triplets. Their time boundaries are not identical; intended puzzle relation remains unknown.','checks':checks,'result':'All 12 visual symbols and all 12 Morse triplets agree with the community transcript. B4G/D5G at video1 p5 and B4G/A2B at video7 p2 confirmed. A3O/F5B remains stable in both videos.'}
(root/'recording_validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps({'videos':2,'observations':12,'allVisualMatch':True,'allMorseMatch':True,'sourceSHA256':result['source']['sha256']},indent=2))
