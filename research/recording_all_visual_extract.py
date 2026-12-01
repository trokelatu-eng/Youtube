"""Independent screen-recording grid and visible-title extraction.

This extraction stage does not open the community transcript. Only title and
grid crops are retained as evidence, never full phone-interface screenshots.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, io, json, os, re, subprocess, time
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'recording_all_visual_work'
WORK.mkdir(exist_ok=True)
FILES=sorted(p for p in (ROOT/'upload').glob('*22-*.mp4') if '22-00-17' not in p.name)
PALETTE={'R':[255,0,0],'O':[255,165,0],'Y':[255,255,0],'G':[0,128,0],'B':[0,0,255],'I':[75,0,130],'V':[148,0,211]}
COLORS=list(PALETTE)
PC=np.array(list(PALETTE.values()),dtype=float)
PC/=PC.max(axis=1)[:,None]

def ocr_title(q):
 t,arr=q
 im=Image.fromarray(arr).convert('L').resize((900,108))
 # OCR sees exactly the title line, without external puzzle data.
 im=im.point(lambda p:255 if p>140 else 0)
 b=io.BytesIO();im.save(b,format='PNG')
 r=subprocess.run(['tesseract','stdin','stdout','--psm','7'],input=b.getvalue(),capture_output=True,env={**os.environ,'OMP_THREAD_LIMIT':'1'})
 txt=r.stdout.decode(errors='replace').strip()
 m=re.search(r'Arcus\s+Grid\s+([0-9]{6})\b',txt,re.I)
 return {'time_s':t,'ocr_text':txt,'video':int(m.group(1)) if m else None,'literal_number':m.group(1) if m else None}

def extract(p):
 key=p.stem.split(' ')[-1]
 cache=WORK/(key+'_independent.json')
 if cache.exists(): return json.loads(cache.read_text())
 # Fixed coordinates were chosen from actual frames before transcript access.
 title_raw=subprocess.run(['ffmpeg','-v','error','-i',str(p),'-vf','fps=1,crop=300:36:8:384','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
 title_frames=np.frombuffer(title_raw,np.uint8).reshape(-1,36,300,3)
 with ThreadPoolExecutor(max_workers=4) as pool:
  titles=list(pool.map(ocr_title,enumerate(title_frames)))
 print(p.name,'titles OCR complete',len(titles),flush=True)
 # Process the full grid at 10 fps; each observed colour phase lasts about1s.
 proc=subprocess.Popen(['ffmpeg','-v','error','-i',str(p),'-vf','fps=10,crop=224:224:144:111','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
 events=[]; traces=[]; reps=[];i=0
 patches=[(round((c+.5)*224/6),round((r+.5)*224/6)) for r in range(6) for c in range(6)]
 while True:
  raw=proc.stdout.read(224*224*3)
  if not raw:break
  if len(raw)!=224*224*3:raise RuntimeError('Partial video frame')
  f=np.frombuffer(raw,np.uint8).reshape(224,224,3)
  values=np.array([np.median(f[y-3:y+4,x-3:x+4],axis=(0,1)) for x,y in patches])
  mx=values.max(axis=1); chroma=mx-values.min(axis=1)
  cand=np.flatnonzero((chroma>25)&(mx>30))
  symbol=None; detail=None
  if len(cand)==1:
   k=int(cand[0]);v=values[k]; ds=np.linalg.norm(PC-v/mx[k],axis=1); order=np.argsort(ds)
   if ds[order[0]]<.38:
    symbol=chr(65+k%6)+str(1+k//6)+COLORS[order[0]]
    detail={'rgb':v.tolist(),'distance':float(ds[order[0]]),'margin':float(ds[order[1]]-ds[order[0]])}
  traces.append({'t':i/10,'symbol':symbol,'candidate_count':len(cand),'detail':detail})
  if symbol is not None:
   if events and events[-1]['symbol']==symbol and i/10-events[-1]['last_s']<.25:
    events[-1]['last_s']=i/10;events[-1]['samples']+=1
   else:
    events.append({'symbol':symbol,'first_s':i/10,'last_s':i/10,'samples':1,'first_detail':detail,'evidence_frame_index':len(reps)})
    reps.append(f.copy())
  i+=1
 proc.stdout.close(); assert proc.wait()==0
 events=[e for e in events if e['samples']>=2]
 # Preserve independent chronological events, including thumbnails/frozen tails.
 out={'source_filename':p.name,'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'grid_fps':10,'grid_roi':[144,111,224,224],'title_fps':1,'title_roi':[8,384,300,36],'transcript_consulted':False,'title_samples':titles,'events':events,'limitations':'Title sample boundaries are +/-1s. Grid visibility includes possible thumbnails and frozen end frames. Events are not yet equated with six video phases.'}
 cache.write_text(json.dumps(out,indent=2)+'\n')
 (WORK/(key+'_traces.json')).write_text(json.dumps(traces))
 np.savez_compressed(WORK/(key+'_reps.npz'),frames=np.array(reps))
 np.savez_compressed(WORK/(key+'_titles.npz'),frames=title_frames)
 print(p.name,'events',len(events),'unique titles',sorted({x['video'] for x in titles if x['video'] is not None}),flush=True)
 return out

if __name__=='__main__':
 outputs=[extract(p) for p in FILES]
 (ROOT/'recording_all_visual_independent.json').write_text(json.dumps({'stage':'Independent of community transcript','sources':outputs},indent=2)+'\n')
 print('Saved independent visual results',flush=True)
