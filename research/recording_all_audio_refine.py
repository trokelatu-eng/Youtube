"""Targeted signal-only smooth-envelope alternatives for flagged characters.

This is a post-comparison diagnostic: target locations were flagged by model
disagreement or a transcript comparison, but every A-Z/0-9 candidate is scored
without an expected character as an input. No raw transcript is modified.
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parent
raw=json.loads((ROOT/'recording_all_audio_independent.json').read_text())
titles=json.loads((ROOT/'recording_all_visual_title_alignment_independent.json').read_text())
lookup={m['video']:(f,b) for f,v in zip(raw['files'],titles['files']) for b,m in zip(f['blocks'],v['blocks']) if b['complete_play_candidate']}
codes=dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
 ['.-','-...','-.-.','-..','.','..-.','--.','....','..','.---','-.-','.-..','--','-.','---','.--.','--.-','.-.','...','-','..-','...-','.--','-..-','-.--','--..','-----','.----','..---','...--','....-','.....','-....','--...','---..','----.']))
def refine(video,idx):
 f,b=lookup[video];char=b['characters'][idx-1]
 env=np.load(ROOT/'recording_all_audio_work'/f"file{f['file_index']}.npz")['env']
 a,z=char['observed_region'];lo=int((a-.035)*1000);hi=int((z+.040)*1000)
 ee=env[lo:hi].astype(float);tt=np.arange(lo,hi)/1000
 ee/=max(.001,np.max(ee))
 us=np.arange(.019,.02601,.0001);offsets=np.arange(-.012,.01201,.001)
 ug,og=np.meshgrid(us,offsets,indexing='ij');ug=ug.ravel();starts=a+og.ravel()
 scores=[]
 for c,code in codes.items():
  length=sum(1 if q=='.' else 3 for q in code)+len(code)-1
  valid=abs(starts+length*ug-z)<.020
  u=ug[valid];st=starts[valid]
  if not len(u):continue
  pred=np.zeros((len(u),len(tt)),dtype=float);pos=0
  for q in code:
   w=1 if q=='.' else 3
   pred+=((tt[None,:]>=st[:,None]+pos*u[:,None])&(tt[None,:]<st[:,None]+(pos+w)*u[:,None]))
   pos+=w+1
  best=None
  for sigma in [0,2,4,6,8,10,12,14,16]:
   p=pred if sigma==0 else np.sqrt(gaussian_filter1d(pred,sigma=sigma,axis=1,mode='constant'))
   amp=np.maximum(0,(p@ee)/(np.sum(p*p,axis=1)+1e-12))
   cost=np.mean((ee[None,:]-amp[:,None]*p)**2,axis=1)
   k=int(np.argmin(cost))
   item={'char':c,'code':code,'cost':float(cost[k]),'unit_s':float(u[k]),'start_s':float(st[k]),'smooth_energy_sigma_ms':sigma,'amplitude':float(amp[k])}
   if best is None or item['cost']<best['cost']:best=item
  scores.append(best)
 scores.sort(key=lambda c:c['cost'])
 role=char['role_alphabet']
 result={'video':video,'character_index':idx,'source_file':f['source_filename'],'observed_region':[a,z],
         'unrestricted_best':scores[:8],'role_best':[v for v in scores if v['char'] in role][:7],
         'limitation':'Flexible shape/tempo fit; candidate costs are diagnostics, not calibrated posterior probabilities.'}
 return result

targets=[]
for video,(f,b) in sorted(lookup.items()):
 for c in b['characters'][:-1]:
  unrestricted=c['unrestricted_best'];role=c['role_best']
  if not role or not unrestricted:continue
  if unrestricted[0]['char']!=role[0]['char'] or role[0]['cost']>.1 or (len(role)>1 and role[1]['cost']-role[0]['cost']<.015):
   targets.append((video,c['character_index']))
results=[]
for video,idx in targets:
 result=refine(video,idx);results.append(result)
 print(video,idx,[(x['char'],round(x['cost'],5),round(x['unit_s']*1000,2),x['smooth_energy_sigma_ms']) for x in result['unrestricted_best'][:4]],flush=True)
(ROOT/'recording_all_audio_refinement.json').write_text(json.dumps({'method':'All-letter/digit Gaussian-smoothed energy templates with free19..26ms local unit and fitted amplitude. All nonterminal characters with unrestricted/role disagreement, raw rectangular cost>0.1, or role cost margin<0.015 are included. No expected output enters scoring.','target_rule_selected_without_transcript_values':True,'results':results},indent=2))
