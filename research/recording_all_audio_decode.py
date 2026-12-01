"""Signal-driven full-corpus Morse audit, without reading the transcript.

Source names/time windows are not assigned video IDs until a separate title
audit is joined. Some prior examples were known to the analyst; this is not
a claim of complete human blinding. The decoding algorithm has no transcript
input. Work arrays are transient and are not intended for the archive.
"""
from pathlib import Path
from datetime import datetime, timezone
import json, hashlib, subprocess, argparse
import numpy as np
from scipy.ndimage import uniform_filter1d

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--threshold-fraction',type=float,default=.12)
parser.add_argument('--output',default='recording_all_audio_independent.json')
args=parser.parse_args()
WORK=ROOT/'recording_all_audio_work'
WORK.mkdir(exist_ok=True)
FILES=['22-18-37','22-23-33','22-32-14','22-37-26','22-41-43','22-45-47']
CODES=dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
 ['.-','-...','-.-.','-..','.','..-.','--.','....','..','.---','-.-','.-..','--','-.','---','.--.','--.-','.-.','...','-','..-','...-','.--','-..-','-.--','--..','-----','.----','..---','...--','....-','.....','-....','--...','---..','----.']))
LENGTH={c:sum(1 if q=='.' else 3 for q in code)+len(code)-1 for c,code in CODES.items()}
INTERVALS={}
for c,code in CODES.items():
 pos=0;ints=[]
 for q in code:
  width=1 if q=='.' else 3
  ints.append((pos,pos+width));pos+=width+1
 INTERVALS[c]=ints

def segment(env,threshold):
 active=env>threshold
 ds=np.diff(np.r_[False,active,False].astype(int))
 pieces=[(a,b) for a,b in zip(np.flatnonzero(ds==1),np.flatnonzero(ds==-1)) if b-a>=3]
 chars=[]
 for a,b in pieces:
  if chars and a-chars[-1][1]<45:chars[-1]=(chars[-1][0],b)
  else:chars.append((a,b))
 blocks=[];k=0
 for i,(a,b) in enumerate(chars):
  if i==len(chars)-1 or chars[i+1][0]-b>1000:
   blocks.append({'block':len(blocks)+1,'start_s':chars[k][0]/1000,'end_s':b/1000,
                  'characters':[(aa/1000,bb/1000) for aa,bb in chars[k:i+1]],'character_count':i-k+1});k=i+1
 return blocks

def lattice(chars):
 t=np.array([v[0] for v in chars]);t-=t[0]
 if len(t)<10:return {'unit_s':.024,'coherence':None,'limited_short_block':True}
 us=np.linspace(.019,.026,7001)
 coh=abs(np.exp(2j*np.pi*t[None,:]/(2*us[:,None])).mean(axis=1));k=coh.argmax()
 return {'unit_s':float(us[k]),'coherence':float(coh[k])}

def fit_character(env,a,b,unit,censored=False,next_start=None):
 # All alphabets and endpoint truncations are evaluated on the same samples.
 lo=int(round((a-.010)*1000))
 en=b if censored else min(b+.025,next_start-.020) if next_start else b+.025
 hi=int(round(en*1000))+1
 ee=env[max(0,lo):hi].astype(float)
 tt=np.arange(max(0,lo),hi)/1000
 ee=np.clip(ee/max(.001,np.quantile(ee,.85)),0,1.3)
 cumulative=np.r_[0,np.cumsum(ee)]
 us=np.arange(unit-.00045,unit+.000451,.00005)
 offsets=np.arange(-.002,.00801,.0005)
 ug,og=np.meshgrid(us,offsets,indexing='ij');ug=ug.ravel();starts=a+og.ravel()
 choices=[]
 for c,intervals in INTERVALS.items():
  score=np.full(len(ug),np.sum(ee*ee))
  for l,r in intervals:
   left=np.searchsorted(tt,starts+l*ug);right=np.searchsorted(tt,starts+r*ug)
   score+=(right-left)-2*(cumulative[right]-cumulative[left])
  ends=starts+LENGTH[c]*ug
  if not censored:score[abs(ends-b)>.018]=np.inf
  score/=len(ee)
  k=int(np.argmin(score))
  if np.isfinite(score[k]):choices.append({'char':c,'code':CODES[c],'cost':float(score[k]),'unit_s':float(ug[k]),'start_s':float(starts[k]),'predicted_end_s':float(ends[k])})
 choices.sort(key=lambda v:v['cost'])
 return choices

files=[]
for fi,label in enumerate(FILES,1):
 source=ROOT/'upload'/f'ScreenRecording_11-30-2026 {label}_1.mp4'
 cache=WORK/f'file{fi}.npz'
 if cache.exists():env=np.load(cache)['env']
 else:
  raw=subprocess.run(['ffmpeg','-v','error','-i',str(source),'-vn','-ar','8000','-ac','1','-f','f32le','-'],capture_output=True,check=True).stdout
  x=np.frombuffer(raw,'<f4').copy()
  env=np.sqrt(np.maximum(0,uniform_filter1d(x*x,size=41)))[::8]
  np.savez(cache,x=x,env=env)
 scale=float(np.quantile(env,.99));threshold=max(.003,scale*args.threshold_fraction)
 blocks=segment(env,threshold)
 f={'file_index':fi,'source_filename':source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'rms_scale':scale,'threshold':threshold,'blocks':[],
    'segmentation_robustness':[{'fraction_of_99pct_rms':v,'character_counts':[b['character_count'] for b in segment(env,max(.003,scale*v))]} for v in [.08,.10,.12,.15,.20,.25]]}
 for b in blocks:
  prior=lattice(b['characters']);unit=prior['unit_s'];out=[]
  for ci,(a,z) in enumerate(b['characters']):
   final=ci==len(b['characters'])-1
   next_start=None if final else b['characters'][ci+1][0]
   full=fit_character(env,a,z,unit,False,next_start)
   cens=fit_character(env,a,z,unit,True,None) if final else []
   role=('ABCDEF','123456','ROYGBIV')[ci%3]
   allowed=[c for c in full if c['char'] in role]
   allowed_cens=[c for c in cens if c['char'] in role]
   chosen=allowed[0]['char'] if allowed else '?'
   status='full_template_candidate'
   # Save conservative accepted endpoints. Near common clip lengths a partial
   # final element may imitate a short complete element, so keep alternatives.
   potential_cut=bool(final and (b['end_s']-b['start_s']>5.85 or len(b['characters'])<18))
   if potential_cut:
    good=[c for c in allowed_cens if c['cost']<=allowed_cens[0]['cost']+.007] if allowed_cens else []
    chosen=good[0]['char'] if len(good)==1 else '?'
    status='terminal_unique_prefix_candidate' if len(good)==1 else 'terminal_ambiguous'
   out.append({'character_index':ci+1,'role_alphabet':role,'observed_region':[a,z],
               'unrestricted_best':full[:5],'role_best':allowed[:4],
               'terminal_censored_unrestricted':cens[:8],
               'terminal_censored_role':allowed_cens,
               'accepted_initial':chosen,'initial_status':status,'potential_terminal_cut':potential_cut})
  text=''.join(c['accepted_initial'] for c in out)
  padded=text+'?'*(18-len(text)) if 10<=len(text)<18 else text
  row={'block':b['block'],'audio_region_s':[b['start_s'],b['end_s']],
       'character_count':b['character_count'],'onset_lattice':prior,'characters':out,
       'initial_text':padded,'initial_triplets':[padded[i:i+3] for i in range(0,len(padded),3)],
       'missing_terminal_regions':max(0,18-len(text)) if len(text)>=10 else None,
       'complete_play_candidate':len(text)>=10}
  f['blocks'].append(row)
  warnings=[c['character_index'] for c in out if c['unrestricted_best'] and c['role_best'] and c['unrestricted_best'][0]['char']!=c['role_best'][0]['char']]
  print(fi,b['block'],padded,round(unit*1000,3),'unrestricted-role disagreements',warnings,flush=True)
 files.append(f)
 (ROOT/args.output).write_text(json.dumps({
   'stage':'Signal-only algorithm; no transcript input or matching. Provisional candidate endpoints require explicit audit.',
   'human_blinding_limit':'Analyst had inherited earlier examples (1,7,20,27) and was told the proposed repeated-input test in28. All new choices are computed from signal without expected transcript text.',
   'saved_utc':datetime.now(timezone.utc).isoformat(),'transcript_consulted_by_script':False,'threshold_fraction':args.threshold_fraction,'files':files},indent=2))
