"""Controls for exploratory leads in arcus_rainbow2_analysis.py."""
import json,collections
import numpy as np
raw=json.load(open('arcus_data.json'));R=[r for v in raw['videos'] for r in v['records']]
C='ROYGBIV';rng=np.random.default_rng(2026113002);out={}

def metrics(a):
    x=a[:,:-1];y=a[:,1:];valid=(x>=0)&(y>=0)
    return np.array([((x==y)&valid).sum(),(((y-x)%7==1)&valid).sum(),((y-x==1)&valid).sum(),(((y-x)%7==6)&valid).sum()])
for side in ('visual','morse'):
    a=np.array([C.find(r[side+'Color']) for r in R]).reshape(96,6)
    obs=np.stack([metrics(a),metrics(a[:48]),metrics(a[48:])]);null=[]
    for _ in range(10000):
        order=np.argsort(rng.random((96,6)),axis=1);b=np.take_along_axis(a,order,axis=1)
        null.append([metrics(b),metrics(b[:48]),metrics(b[48:])])
    null=np.array(null)
    out[side+'_within_video_shuffle']={'metric_names':['same_adjacent','next_ROYGBIV_mod7','next_ROYGBIV_no_wrap','previous_ROYGBIV_mod7'],
      'subsets':['all96','first48','last48'],'observed':obs.tolist(),'mean':null.mean(0).tolist(),'sd':null.std(0).tolist(),
      'p_lower':((1+(null<=obs).sum(0))/10001).tolist(),'p_upper':((1+(null>=obs).sum(0))/10001).tolist(),
      'interpretation':'Exploratory; preserves every video color inventory, so controls for within-video diversity; halves are a retrospective consistency check, not an untouched holdout.'}

# Follow up the strongest selected lag. Keep this explicitly exploratory.
channels=[];details={}
for c in C:
    # All visual colors and all coordinates are known, including video 27 p6.
    rr=[r for r in R if r['visualColor']==c]
    a=np.array([(ord(r['morseCoord'][0])-65)*6+int(r['morseCoord'][1])-1 for r in rr])
    v=np.array([r['video'] for r in rr]);blocks=(v-1)//12
    channels.append((a,v,blocks))
    pairs=[(x,y) for x,y in zip(rr,rr[17:])]
    details[c]={'n':len(pairs),'matches':sum(x['morseCoord']==y['morseCoord'] for x,y in pairs),
      'match_examples':[{'first':[x['video'],x['position'],x['morse']],'second':[y['video'],y['position'],y['morse']]} for x,y in pairs if x['morseCoord']==y['morseCoord']]}
def lag_counts(ch):
    ans=[]
    for lag in (17,34,51,68):
        n=m=0
        for a,v,b in ch:
            if len(a)>lag:n+=len(a)-lag;m+=(a[:-lag]==a[lag:]).sum()
        ans.append(int(m))
    for mode in ('first','last','cross'):
        n=m=0
        for a,v,b in ch:
            mask= v[17:]<=48 if mode=='first' else v[:-17]>48 if mode=='last' else (v[:-17]<=48)&(v[17:]>48)
            n+=mask.sum();m+=((a[:-17]==a[17:])&mask).sum()
        ans.append(int(m))
    return ans
obs=np.array(lag_counts(channels));null=[]
for _ in range(10000):
    ch=[]
    for a,v,b in channels:
        x=a.copy()
        for block in range(8):
            ix=np.where(b==block)[0];x[ix]=rng.permutation(x[ix])
        ch.append((x,v,b))
    null.append(lag_counts(ch))
null=np.array(null)
out['demux_lag17_followup']={'metric_names':['lag17','lag34','lag51','lag68','lag17_first48','lag17_last48','lag17_cross_halves'],
   'observed':obs.tolist(),'null_mean':null.mean(0).tolist(),'null_sd':null.std(0).tolist(),
   'p_upper':((1+(null>=obs).sum(0))/10001).tolist(),'by_color':details,
   'caveat':'Selected on all data from 288 tests; follow-up p-values are descriptive and not independent confirmations. Period multiples are a necessary consistency check for a literal cycle.'}

# Standard fixed ROYGBIV -> 3-bit encoding, using only cyclic origin/reversal,
# and both bit directions. Preserve the unknown Morse event as unknown bits.
# No arbitrary seven-color permutations; no search for short English scraps.
best=[];tested=0
for source in ('visualColor','morseColor','xor','difference_mod7','sum_mod7'):
 for origin in range(7):
  for direction in (1,-1):
   for base in (0,1):
    vals=[]
    for r in R:
     m=C.find(r['morseColor']);v=C.find(r['visualColor'])
     a=(direction*v+origin)%7+base;b=None if m<0 else (direction*m+origin)%7+base
     if source=='visualColor':q=a
     elif source=='morseColor':q=b
     elif b is None:q=None
     elif source=='xor':q=a^b
     elif source=='difference_mod7':q=(a-b)%7+base
     else:q=(a+b-2*base)%7+base
     vals.append(q)
    for reverse in (False,True):
     seq=vals[::-1] if reverse else vals
     for bitreverse in (False,True):
      bits=[]
      for v in seq:bits.extend([None]*3 if v is None else list(f'{v:03b}'[::-1] if bitreverse else f'{v:03b}'))
      for phase in range(8):
       octets=[bits[i:i+8] for i in range(phase,len(bits)-7,8)]
       bb=[None if None in b else int(''.join(b),2) for b in octets]
       known=[b for b in bb if b is not None];n=len(known);p=sum(32<=b<=126 or b in (9,10,13) for b in known);letters=sum(65<=b<=90 or 97<=b<=122 or b==32 for b in known)
       tested+=1;entry={'source':source,'origin':origin,'direction':direction,'base':base,'reverse_events':reverse,'reverse_triplet_bits':bitreverse,'byte_phase':phase,'known_bytes':n,'ascii_count':p,'letter_space_count':letters,'ratio':p/n,'preview':''.join(chr(b) if b is not None and 32<=b<=126 else '·' for b in bb)}
       best.append(entry)
best.sort(key=lambda x:(x['ratio'],x['letter_space_count']),reverse=True)
out['natural_rainbow_3bit_encodings']={'tested':tested,'best_10':best[:10],
 'criterion':'Whole-output ASCII/letters, not isolated snippets. This does not test arbitrary color permutations, compression, or encryption.'}
json.dump(out,open('arcus_rainbow2_followup_results.json','w'),indent=2)
print(json.dumps({k:v for k,v in out.items() if k!='natural_rainbow_3bit_encodings'},indent=2))
print('3bit',tested,best[0])
