"""Independent character-template decoder; does not read arcus_data.json."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
ROOT=Path(__file__).resolve().parent
if not (ROOT/'recording2_audio_mono.wav').exists():
 source=ROOT/'upload'/'ScreenRecording_11-30-2026 22-00-17_1.mp4'
 if not source.exists(): source=ROOT/source.name
 if not source.exists(): raise FileNotFoundError('Place ScreenRecording_11-30-2026 22-00-17_1.mp4 beside this script or in its upload/ subdirectory.')
 subprocess.run(['ffmpeg','-v','error','-i',str(source),'-vn','-ac','1','-ar','44100','-c:a','pcm_s16le',str(ROOT/'recording2_audio_mono.wav')],check=True)
fs,x=wavfile.read(ROOT/'recording2_audio_mono.wav');x=x/32768
r=np.sqrt(uniform_filter1d(x*x,size=221));step=44;t=np.arange(0,len(r),step)/fs;env=r[::step]
codes={'A':'.-','B':'-...','C':'-.-.','D':'-..','E':'.','F':'..-.','G':'--.','H':'....','I':'..','J':'.---','K':'-.-','L':'.-..','M':'--','N':'-.','O':'---','P':'.--.','Q':'--.-','R':'.-.','S':'...','T':'-','U':'..-','V':'...-','W':'.--','X':'-..-','Y':'-.--','Z':'--..','0':'-----','1':'.----','2':'..---','3':'...--','4':'....-','5':'.....','6':'-....','7':'--...','8':'---..','9':'----.'}
patterns={}
for c,s in codes.items():
 p=[]
 for i,ch in enumerate(s):
  if i:p.append(0)
  p += [1]*(1 if ch=='.' else 3)
 patterns[c]=np.array(p)
# Character segmentation uses long silences, not individual pulse thresholds.
mask=r>.04;d=np.diff(np.r_[False,mask,False].astype(int));seg=[(a,b) for a,b in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)) if b-a>fs*.002];chars=[]
for a,b in seg:
 if chars and a-chars[-1][1]<fs*.045:chars[-1]=(chars[-1][0],b)
 else:chars.append((a,b))
blocks=[];start=0
for i in range(len(chars)):
 if i==len(chars)-1 or chars[i+1][0]-chars[i][1]>fs:
  blocks.append(chars[start:i+1]);start=i+1
results=[]
for bi,block in enumerate(blocks):
 out=[]
 for ci,(aa,bb) in enumerate(block):
  a,b=aa/fs,bb/fs
  end=min(b+.020,block[ci+1][0]/fs-.020) if ci+1<len(block) else b
  z=(t>=a-.010)&(t<=end);tt=t[z];ee=env[z];ee=np.clip(ee/np.quantile(ee,.85),0,1.3)
  choices=[]
  for c,p in patterns.items():
   best=None
   for unit in np.arange(.020,.02501,.0001):
    for offset in np.arange(-.004,.0121,.0005):
     on=a+offset
     if ci<len(block)-1 and abs(on+len(p)*unit-b)>.020:continue
     k=np.floor((tt-on)/unit).astype(int);valid=(k>=0)&(k<len(p));pred=np.zeros(len(k));pred[valid]=p[k[valid]]
     error=float(np.mean((ee-pred)**2))
     entry={'char':c,'code':codes[c],'cost':error,'unit_s':float(unit),'start_s':float(on),'predicted_end_s':float(on+len(p)*unit)}
     if best is None or error<best['cost']:best=entry
   if best is not None: choices.append(best)
  choices.sort(key=lambda a:a['cost']);role='ABCDEF' if ci%3==0 else '123456' if ci%3==1 else 'ROYGBIV'
  allowed=sorted([q for q in choices if q['char'] in role],key=lambda q:q['cost'])
  out.append({'character_index':ci+1,'observed_region':[a,b],'role_alphabet':role,'unrestricted_best':choices[:5],'role_best':allowed[:3],'terminal_right_censored':ci==len(block)-1})
  print(bi+1,ci+1,round(a,4),round(b,4),'all',[(q['char'],round(q['cost'],3),round(q['unit_s']*1000,1)) for q in choices[:3]],'role',[(q['char'],round(q['cost'],3)) for q in allowed[:3]],flush=True)
 results.append({'block':bi+1,'characters':out,'unrestricted_text':''.join(z['unrestricted_best'][0]['char'] for z in out),'role_text':''.join(z['role_best'][0]['char'] for z in out)})
conclusions=[]
for block in results:
 terminal=block['characters'][-1]
 tied=[c for c in terminal['role_best'] if abs(c['cost']-terminal['role_best'][0]['cost'])<1e-10]
 accepted=block['role_text'][:-1]+('?' if len(tied)>1 else block['role_text'][-1])
 block['independent_text']=accepted
 block['raw_candidate_text_warning']='role_text and unrestricted_text are automatic first-ranked candidates, not accepted assignments for tied terminal fragments. Use independent_text.'
 conclusions.append({'block':block['block'],'triplets':[accepted[i:i+3] for i in range(0,len(accepted),3)],'terminal_character_incomplete':True,'qualification':'Terminal pulse is clipped. A unique -.- prefix supports Y in block 1; block 2 contains only a dot-sized beginning and remains unknown, including possibility of a clipped dash.'})
(ROOT/'recording2_audio_template_independent.json').write_text(json.dumps({'stage':'Independent of transcript. Template matching, with right-censored terminal characters; role alphabet only, not expected text.','independent_conclusion_saved_utc':datetime.now(timezone.utc).isoformat(),'transcript_consulted':False,'independent_conclusions':conclusions,'blocks':results},indent=2))
