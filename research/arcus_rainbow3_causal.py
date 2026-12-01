"""Arcus color-order follow-up with exact inventory and conditional controls.

No text decoding or arbitrary key fitting. Python stdlib + NumPy.
The switch-chain control has a uniform stationary distribution on its connected
component; irreducibility over the entire constrained space is not proved.
Diagnostics are reported rather than silently treating MCMC as exact sampling.
"""
from pathlib import Path
import json, itertools, collections, random, math, time
import numpy as np

P=Path(__file__).resolve().parent
raw=json.loads((P/'arcus_data.json').read_text()); R=raw['records']; C='ROYGBIV'
A=np.array([C.index(r['visualColor']) for r in R],dtype=int).reshape(96,6)
ORDERS=np.array(list(itertools.permutations(range(7))),dtype=int)

def trans(a):
    t=np.zeros((7,7),dtype=int)
    for row in a:
        for x,y in zip(row,row[1:]):t[x,y]+=1
    return t

def inv_expect(a):
    e=np.zeros((7,7),float)
    for row in a:
        n=np.bincount(row,minlength=7);e+=(np.outer(n,n)-np.diag(n))/6
    return e

def metrics(row,order=tuple(range(7))):
    rank={c:i for i,c in enumerate(order)};x=[rank[c] for c in row]
    f=sum(y-x==1 for x,y in zip(x,x[1:]));b=sum(y-x==-1 for x,y in zip(x,x[1:]))
    gb=sum(x==3 and y==4 for x,y in zip(row,row[1:]));iv=sum(x==5 and y==6 for x,y in zip(row,row[1:]))
    ascending=sum(y>x for x,y in zip(x,x[1:]));inversions=sum(x[i]>x[j] for i in range(6) for j in range(i+1,6))
    noninv=sum(x[i]<x[j] for i in range(6) for j in range(i+1,6))
    other=sum(rank[y]-rank[x]==1 and (x,y) not in ((3,4),(5,6)) for x,y in zip(row,row[1:]))
    return np.array([f,b,gb,iv,other,ascending,inversions,noninv])

PERMS={}
def perms(row):
    key=tuple(sorted(row))
    if key not in PERMS:PERMS[key]=np.array(sorted(set(itertools.permutations(key))),dtype=int)
    return PERMS[key]

def exact_metrics(a,order=tuple(range(7))):
    obs=sum((metrics(row,order) for row in a),start=np.zeros(8,int));dist=[np.array([1.]) for _ in range(8)]
    for row in a:
        mm=np.array([metrics(p,order) for p in perms(row)])
        for k in range(8):
            h=np.bincount(mm[:,k]).astype(float)/len(mm);dist[k]=np.convolve(dist[k],h)
    return [{'observed':int(v),'exact_null_mean':float(np.dot(np.arange(len(d)),d)),
             'p_upper':float(d[v:].sum()),'p_lower':float(d[:v+1].sum()),'probability_sum':float(d.sum())}
            for v,d in zip(obs,dist)]

tables=[]
for name,a in [('all',A),('first48',A[:48]),('last48',A[48:])]:
    t=trans(a);e=inv_expect(a);scores=t[ORDERS[:,:-1],ORDERS[:,1:]].sum(1)
    pc=np.array([np.bincount(a[:,i],minlength=7) for i in range(6)])
    ep=sum((np.outer(pc[i],pc[i+1])/len(a) for i in range(5)),start=np.zeros((7,7)))
    tables.append({'subset':name,'transition':t.tolist(),'inventory_expected':e.tolist(),'position_only_expected':ep.tolist(),
      'position_color_counts':pc.tolist(),'exact_inventory_metrics':exact_metrics(a),
      'ROYGBIV_rank_among_5040':int((scores>sum(t[i,i+1] for i in range(6))).sum()+1),
      'best_order_score':int(scores.max()),'best_orders':[''.join(C[c] for c in o) for o in ORDERS[scores==scores.max()]]})

train=trans(A[:48]);test=trans(A[48:]);s1=train[ORDERS[:,:-1],ORDERS[:,1:]].sum(1);s2=test[ORDERS[:,:-1],ORDERS[:,1:]].sum(1)
best=np.flatnonzero(s1==s1.max());cross=[]
for i in best:
    o=tuple(ORDERS[i]); mm=exact_metrics(A[48:],o)
    cross.append({'order':''.join(C[c] for c in o),'train_score':int(s1[i]),'test_score':int(s2[i]),'test_inventory_control':mm[0]})

# Color-space physical neighbors: observed pair-specific coordinates.
space={}
for pair in ['GB','IV','BG','VI','other']:
    rr=[]
    for k in range(96):
        for p in range(5):
            a,b=R[k*6+p:k*6+p+2];q=a['visualColor']+b['visualColor']
            if q==pair or (pair=='other' and q not in ['GB','IV','BG','VI']):
                ca=a['visualCoord'];cb=b['visualCoord'];dx=ord(cb[0])-ord(ca[0]);dy=int(cb[1])-int(ca[1])
                rr.append({'video':k+1,'positions':[p+1,p+2],'from':a['visual'],'to':b['visual'],'morse_from':a['morse'],'morse_to':b['morse'],
                  'dx':dx,'dy':dy,'manhattan':abs(dx)+abs(dy)})
    space[pair]={'n':len(rr),'same_coordinate':sum(r['dx']==r['dy']==0 for r in rr),'same_column':sum(r['dx']==0 for r in rr),
      'same_row':sum(r['dy']==0 for r in rr),'mean_manhattan':sum(r['manhattan'] for r in rr)/len(rr),'records':rr if pair!='other' else []}

BASE_OUT={'source_sha256':raw['sha256'],'all_visual_events':576,'color_order':C,
 'metric_names':['rainbow_forward_no_wrap','rainbow_backward_no_wrap','G_to_B','I_to_V','other_four_rainbow_edges','any_ascending_adjacent','inversions_all15_pairs','noninversions_all15_pairs'],
 'tables':tables,'train_select_test_score':cross,
 'cross_validation_caveat':'Retrospective split, not untouched held-out data: earlier rounds already inspected both halves. Optimizing on first48 is shown to expose instability of arbitrary color-order searches.',
 'coordinate_pair_summary':space}
print('Exact inventory and order comparisons finished',flush=True)

MASKS=[tuple(p for p in range(6) if mask>>p&1) for mask in range(1,64) if mask.bit_count()>=2]
WEIGHTS=[1<<(3*c) for c in range(7)]

def color_counts_cols(a):
    return tuple(tuple(sum(row[p]==c for row in a) for c in range(7)) for p in range(6))

def sample_chain(seed,burn=300000,thin=1500,nsamples=3000):
    rng=random.Random(seed); a=A.tolist();n=len(a);base_inventory=[sorted(row) for row in a];basecols=color_counts_cols(a)
    t=trans(a);samples=[];hamming=[];accepted=0;attempts=burn+thin*nsamples
    for step in range(attempts):
        i=rng.randrange(n);j=rng.randrange(n-1);j+=j>=i;mask=MASKS[rng.randrange(len(MASKS))]
        ai=a[i];aj=a[j]
        if sum(WEIGHTS[ai[p]] for p in mask)==sum(WEIGHTS[aj[p]] for p in mask) and any(ai[p]!=aj[p] for p in mask):
            for row in (ai,aj):
                for x,y in zip(row,row[1:]):t[x,y]-=1
            for p in mask:ai[p],aj[p]=aj[p],ai[p]
            for row in (ai,aj):
                for x,y in zip(row,row[1:]):t[x,y]+=1
            accepted+=1
        if step>=burn and (step-burn)%thin==thin-1:
            samples.append([sum(t[k,k+1] for k in range(6)),t[3,4],t[5,6],sum(t[k,k+1] for k in [0,1,2,4]),sum(t[k,k-1] for k in range(1,7)),sum(t[x,y] for x in range(7) for y in range(x+1,7)),sum(row[i]<row[j] for row in a for i in range(6) for j in range(i+1,6))])
            if len(samples)%100==0:
                assert [sorted(row) for row in a]==base_inventory
                assert color_counts_cols(a)==basecols
                assert np.array_equal(trans(a),t)
                hamming.append(int((np.array(a)!=A).sum()))
    assert len(samples)==nsamples
    return np.array(samples),{'seed':seed,'burn_proposals':burn,'thin_proposals':thin,'samples':nsamples,
      'attempts':attempts,'accepted_nontrivial':accepted,'acceptance_rate':accepted/attempts,
      'hamming_from_original_every100samples':hamming,'all_margins_and_transition_updates_verified':True}

chains=[];diagnostics=[]
for i in range(4):
    arr,d=sample_chain(202611300300+i);chains.append(arr);diagnostics.append(d)
    print('Finished chain',i+1,'mean',arr.mean(0).tolist(),'acceptance',d['acceptance_rate'],flush=True)
ch=np.array(chains);all_samples=ch.reshape(-1,7);means=ch.mean(1);within=ch.var(1,ddof=1).mean(0);between=ch.shape[1]*means.var(0,ddof=1)
rhat=np.sqrt(((ch.shape[1]-1)/ch.shape[1]*within+between/ch.shape[1])/within)
obs_t=trans(A);obs=np.array([sum(obs_t[k,k+1] for k in range(6)),obs_t[3,4],obs_t[5,6],sum(obs_t[k,k+1] for k in [0,1,2,4]),sum(obs_t[k,k-1] for k in range(1,7)),sum(obs_t[x,y] for x in range(7) for y in range(x+1,7)),sum(row[i]<row[j] for row in A for i in range(6) for j in range(i+1,6))])
acf=[]
ess=[]
for k in range(7):
    av=[]
    for lag in (1,5,10,20):
        av.append(float(np.mean([np.corrcoef(c[:-lag,k],c[lag:,k])[0,1] for c in chains])))
    acf.append(av)
    positive=[]
    for lag in range(1,201):
        rho=float(np.mean([np.corrcoef(c[:-lag,k],c[lag:,k])[0,1] for c in chains]))
        if rho<0:break
        positive.append(rho)
    ess.append(float(len(all_samples)/(1+2*sum(positive))))
BASE_OUT['position_and_inventory_conditional_mcmc']={'method':'Symmetric two-row subset exchanges; accept exactly when each row keeps its color inventory. Per-position global color totals are preserved exactly. Subset exchanges include cycles of all lengths2..6, not only2x2 swaps.',
 'limitation':'Uniform stationary measure on the accessible component; no proof of full-state-space irreducibility. R-hat and autocorrelation are practical checks, not a proof of exact independent samples. This is a more demanding diagnostic control, not a confirmatory preregistered significance test.',
 'metric_names':['rainbow_forward_no_wrap','G_to_B','I_to_V','other_four_rainbow_edges','rainbow_backward_no_wrap','any_ascending_adjacent','noninversions_all15_pairs'],
 'observed':obs.tolist(),'mean':all_samples.mean(0).tolist(),'sd':all_samples.std(0).tolist(),
 'p_upper_approx':((1+(all_samples>=obs).sum(0))/(len(all_samples)+1)).tolist(),
 'quantiles_2_5_50_97_5':np.quantile(all_samples,[.025,.5,.975],axis=0).tolist(),
 'chain_means':means.tolist(),'Rhat':rhat.tolist(),'mean_chain_autocorr_lags1_5_10_20':acf,'ESS_positive_acf_approx':ess,'rare_tail_caution':'Tail estimates are correlated and have much larger Monte Carlo error than the nominal12000 count suggests; use means and broad deviations, not precise tiny p-values.','diagnostics':diagnostics}
(P/'arcus_rainbow3_causal_results.json').write_text(json.dumps(BASE_OUT,indent=2))
print(json.dumps(BASE_OUT['position_and_inventory_conditional_mcmc'],indent=2))
