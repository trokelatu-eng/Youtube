"""Bounded follow-up of color pairs and their relation to grid movement.
The pair model was selected after observing GB/IV enrichment. All conclusions
remain exploratory, including retrospective half-splits. No decoding claimed.
"""
from pathlib import Path
import json,itertools
import numpy as np
P=Path(__file__).resolve().parent
raw=json.loads((P/'arcus_data.json').read_text());R=raw['records'];C='ROYGBIV'
A=np.array([C.index(r['visualColor']) for r in R]).reshape(96,6)
XY=np.array([[ord(r['visualCoord'][0])-65,int(r['visualCoord'][1])-1] for r in R]).reshape(96,6,2)
rng=np.random.default_rng(20261130033)

def pairings(a):
    if not a:yield [];return
    x=a[0]
    for j in range(1,len(a)):
        for p in pairings(a[1:j]+a[j+1:]):yield [(x,a[j])]+p

def trans(a):
    return np.bincount((7*a[:,:-1]+a[:,1:]).reshape(-1),minlength=49).reshape(7,7)

models=[]
for single in range(7):
    for pp in pairings([i for i in range(7) if i!=single]):models.append((single,pp))
edge=np.array([pp for _,pp in models]);pairs=np.array([[1,2],[3,4],[5,6]])
ix=next(i for i,(_,pp) in enumerate(models) if [list(p) for p in pp]==pairs.tolist())
def modelscore(t):return (t[edge[:,:,0],edge[:,:,1]]+t[edge[:,:,1],edge[:,:,0]]).sum(1)
scores=np.stack([modelscore(trans(a)) for a in [A,A[:48],A[48:]]],1)
entries=[{'single':C[s],'pairs':[''.join(C[c] for c in p) for p in pp],'scores_all_first48_last48':scores[k].tolist()} for k,(s,pp) in enumerate(models)]
pmask=np.zeros((7,7),int)
for x,y in pairs:pmask[x,y]=pmask[y,x]=1
posperms=np.array(list(itertools.permutations(range(6))))
perrow=pmask[A[:,posperms[:,:-1]],A[:,posperms[:,1:]]].sum(2)
exact={}
for name,rows,obs in [('all',range(96),scores[ix,0]),('first48',range(48),scores[ix,1]),('last48',range(48,96),scores[ix,2])]:
    d=np.array([1.])
    for r in rows:d=np.convolve(d,np.bincount(perrow[r],minlength=6)/720)
    exact[name]={'observed':int(obs),'inventory_null_mean':float(np.dot(np.arange(len(d)),d)),'p_upper':float(d[obs:].sum())}

null=[]
for _ in range(10000):
    o=np.argsort(rng.random((96,6)),axis=1);b=np.take_along_axis(A,o,axis=1);s=modelscore(trans(b))
    null.append([int(s[ix]),int(s.max())])
null=np.array(null)

# Targeted physical check requested after the pair finding. Color sequence stays
# EXACTLY fixed. Coordinates are permuted only inside their own six-event video.
# This preserves both each actual color order and each video's spatial inventory.
delta=(A[:,:-1]+1)^(A[:,1:]+1)
H=np.array([int(n).bit_count() for n in delta.reshape(-1)]).reshape(96,5)
is_pair=(delta==1)
def spatial_metrics(xy):
    dist=np.abs(xy[:,1:]-xy[:,:-1]).sum(2)
    # Remove between-video variation in typical color distance.
    centered_H=H-H.mean(1,keepdims=True)
    cov=float((centered_H*dist).sum())
    diff=float(dist[is_pair].mean()-dist[~is_pair].mean())
    return np.array([cov,diff,int(((dist==0)&is_pair).sum()),int(((dist==1)&is_pair).sum())]),dist
obs,dist=spatial_metrics(XY);sims=[]
for _ in range(10000):
    o=np.argsort(rng.random((96,6)),axis=1);z=np.take_along_axis(XY,o[:,:,None],axis=1)
    sims.append(spatial_metrics(z)[0])
sims=np.array(sims);mu=sims.mean(0)
out={'source_sha256':raw['sha256'],'all_visual_events':576,
 'pair_interpretation':'With ROYGBIV numbered1..7, OY/GB/IV are precisely XOR1 color pairs; R=1 has no partner0. This numeric interpretation was noticed after the transitions were examined, not supplied by the creator.',
 'all_105_partitions':entries,'selected_pair_index':ix,
 'selected_rank_all_first48_last48':[int((scores[:,j]>scores[ix,j]).sum()+1) for j in range(3)],
 'selected_tied_count_all_first48_last48':[int((scores[:,j]==scores[ix,j]).sum()) for j in range(3)],
 'exact_inventory_control':exact,
 'all_partitions_max_control':{'trials':10000,'selected_observed':int(scores[ix,0]),'selected_null_mean':float(null[:,0].mean()),'max_null_mean':float(null[:,1].mean()),'max_null_sd':float(null[:,1].std()),'fraction_max_at_least_observed':float((1+(null[:,1]>=scores[ix,0]).sum())/10001)},
 'retrospective_split_caveat':'The same unique winner appears in both halves, but all data were seen before forming the pair hypothesis. This is consistency, not untouched held-out confirmation.',
 'physical_relation':{'encoding':'Colors1..7, Hamming distance of consecutive color values; Manhattan distance of consecutive visible grid cells.',
   'null':'Randomly permute the six observed coordinates within each video, holding actual color sequence fixed.',
   'metric_names':['sum_within_video_centered_color_Hamming_times_Manhattan','mean_Manhattan_XOR1_minus_other','XOR1_same_cell','XOR1_neighboring_cell'],
   'observed':obs.tolist(),'null_mean':mu.tolist(),'null_sd':sims.std(0).tolist(),
   'p_two_sided_centered_approx':((1+(np.abs(sims-mu)>=np.abs(obs-mu)).sum(0))/10001).tolist(),
   'distance_by_color_Hamming':{str(k):{'n':int((H==k).sum()),'mean_Manhattan':float(dist[H==k].mean())} for k in range(4)},
   'XOR1_count':int(is_pair.sum()),'XOR1_mean_Manhattan':float(dist[is_pair].mean()),'other_mean_Manhattan':float(dist[~is_pair].mean())},
 'limit':'These are aggregate preferences only. 379 of480 consecutive visual pairs do not have XOR1. No deterministic update, text, or complete decryption follows.'}
(P/'arcus_rainbow3_pairs_results.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='all_105_partitions'},indent=2))
