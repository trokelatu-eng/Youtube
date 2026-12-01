"""Join independently measured audio blocks to independent visible titles/grids.

No community-transcript access. Safe to run while extraction is still working.
"""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'recording_all_visual_work'
aud=json.loads((ROOT/'recording_all_audio_blocks_independent.json').read_text())
allfiles=[]
for source in aud['files']:
 key=Path(source['source_filename']).stem.split(' ')[-1]
 cache=WORK/(key+'_independent.json')
 if not cache.exists():continue
 v=json.loads(cache.read_text())
 traces=json.loads((WORK/(key+'_traces.json')).read_text())
 reps=np.load(WORK/(key+'_reps.npz'))['frames']
 titles=np.load(WORK/(key+'_titles.npz'))['frames']
 blocks=[]
 evidence=Image.new('RGB',(960,116*len(source['blocks'])),(24,24,24));draw=ImageDraw.Draw(evidence)
 for bi,b in enumerate(source['blocks']):
  a,z=b['start_s'],b['end_s']
  tv=[t for t in v['title_samples'] if a<=t['time_s']<=z and t['video'] is not None]
  if not tv:tv=[t for t in v['title_samples'] if a-.5<=t['time_s']<=z+1 and t['video'] is not None]
  counts=Counter(t['video'] for t in tv)
  number=counts.most_common(1)[0][0] if counts else None
  complete=(z-a)>3
  positions=[]
  for p in range(6 if complete else 1):
   center=a+.35+p
   candidates=[t for t in traces if abs(t['t']-center)<=.19 and t['symbol'] is not None]
   cnt=Counter(t['symbol'] for t in candidates)
   symbol=cnt.most_common(1)[0][0] if cnt else None
   supporting=[t for t in candidates if t['symbol']==symbol]
   matched=[e for e in v['events'] if e['symbol']==symbol and e['first_s']-.1<=center<=e['last_s']+.1]
   event=matched[0] if len(matched)==1 else None
   positions.append({'position':p+1,'symbol':symbol,'sampling_center_s':center,'supporting_samples':len(supporting),'total_candidate_samples':len(candidates),'sample_symbols':dict(cnt),'event':event})
   if event:
    im=Image.fromarray(reps[event['evidence_frame_index']]).resize((100,100))
    evidence.paste(im,(340+p*102,bi*116+14))
   draw.text((340+p*102,bi*116),str(symbol),fill='white')
  title_sample=next((x for x in tv if x['video']==number),None)
  if title_sample:
   im=Image.fromarray(titles[round(title_sample['time_s'])])
   evidence.paste(im,(8,bi*116+20))
  draw.text((8,bi*116+63),f'block {b["block"]}; audio {a:.3f}-{z:.3f} s',fill='white')
  draw.text((8,bi*116+82),f'video {number}; {"full play" if complete else "partial opening"}',fill='white')
  blocks.append({'block':b['block'],'audio_start_s':a,'audio_end_s':z,'audio_character_regions':b['character_count'],'video':number,'title_votes':dict(counts),'title_samples':tv,'complete_play_candidate':complete,'positions':positions,'visual_sequence':[p['symbol'] for p in positions]})
 fn=f'recording_all_visual_evidence_{source["file_index"]:02d}.png'
 evidence.save(ROOT/fn)
 out={'file_index':source['file_index'],'source_filename':source['source_filename'],'source_sha256':source['source_sha256'],'blocks':blocks,'evidence_file':fn}
 allfiles.append(out)
 print(source['file_index'],[(b['video'],b['visual_sequence']) for b in blocks])
result={'stage':'Independent of community transcript; grid and title readings aligned only to independent audio block windows','source_count':len(allfiles),'files':allfiles,'sampling_method':'One-second positions are sampled at audio-block onset +0.35s + position index, with a +/-0.19s consensus window; observed grid-event spans independently confirm stability. First/last visibility includes possible thumbnail/freeze. Titles are independently OCR-read during the audio block and retained for manual review.'}
(ROOT/'recording_all_visual_title_alignment_independent.json').write_text(json.dumps(result,indent=2)+'\n')
