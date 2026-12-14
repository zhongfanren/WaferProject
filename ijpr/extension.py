"""Robust score diagnostics and certified rank allocation with common inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from .run import OUT,load,BASE,OPTIONS
from .policy import evaluate,caps,action,limit
from .ranks import Plan,set_plan,calibrate,priority,truth_min

def features(z,ctx,kind):
    l=logit(np.clip(z.astype(float),1e-7,1-1e-7))
    mean=l.mean(1)
    if kind=='avg':
        return mean.reshape(-1,1)
    f=[mean,l[:,0],l.min(1),l.max(1),l.std(1),logit(z.astype(float).mean(1).clip(1e-7,1-1e-7))]
    if kind=='context':
        f.extend([np.log1p(ctx*100),np.log1p(100*(ctx.sum(1,keepdims=True)-ctx))])
    return np.stack(f,axis=-1).reshape(len(mean)*8,-1)

def run(panel,file,rows,pairs):
    val,audit,test,seen,seed=load(file,panel)
    rng=np.random.default_rng(seed+2026)
    u=rng.random(len(val[0]))
    ua,ut=rng.random(len(audit[0])),rng.random(len(test[0]))
    lot=panel=='Lots'
    names=('val','audit' if lot else 'cal','test')
    z=np.load(OUT/f'views_{panel}_{seed}.npz')
    ctx=np.load(OUT/f'context_{seed}.npz') if lot else None
    n=len(ua)
    # The archive is ordered by lot. Randomise before making a split baseline.
    perm=rng.permutation(n)
    groups=test[3]
    ng=groups.max()+1
    ref={}
    for kind in (['avg','stack','context'] if lot else ['avg','stack']):
        arrays=[features(z[k],ctx[k] if lot else None,kind) for k in names]
        clf=LogisticRegression(C=1,solver='lbfgs',max_iter=500,tol=1e-8)
        clf.fit(arrays[0],val[1].ravel(),sample_weight=np.repeat(val[2]*len(u),8))
        _,a,t=[(clf.predict_proba(x)[:,1].reshape(-1,8).clip(1e-14,1-1e-14),part[1],part[2])
               for x,part in zip(arrays,(val,audit,test))]
        primary=(kind==('context' if lot else 'stack'))
        scenarios=[s for s in OPTIONS if s==BASE or (primary and ((s.alpha,s.capacity)==(.005,.1)
                                             or (s.miss,s.review)==(10.,.25)))]
        for s in scenarios:
            for method in ['Auto','Single','Margin','Entropy','Bayes','Split','Economic','Fixed']:
                if method in ('Fixed','Economic') and s!=BASE:
                    continue
                if method=='Fixed':
                    yhat,rev=test[0]>=.5,np.zeros(len(ut),bool)
                elif method=='Economic':
                    yhat,rev=action(t[0],s.miss,s.review)
                elif method=='Split':
                    # Spend half the calibration sample on each threshold.
                    h=n//2
                    k=caps(s,h)[1]+1
                    l=caps(s,n-h)[0]+1
                    one,two=perm[:h],perm[h:]
                    rule=calibrate(a[0][one],a[1][one],ua[one],Plan(s.miss,k,0,s.miss))
                    _,route=rule.apply(a[0][two],ua[two])
                    vals=np.where(route,np.inf,truth_min(a[0][two],a[1][two]))
                    threshold=min(1/(1+s.miss),np.partition(vals,l-1)[l-1]) if l else 0.
                    yhat,rev=t[0]>=threshold,rule.apply(t[0],ut)[1]
                else:
                    plan=(Plan(1.,0,limit(n,s.alpha,s.delta)+1,s.miss)
                          if method=='Single' else set_plan(method,s,n))
                    rule=calibrate(a[0],a[1],ua,plan)
                    yhat,rev=rule.apply(t[0],ut)
                    if primary and s==BASE and method=='Bayes':
                        np.savez(OUT/f'deploy_{panel}_{seed}.npz',coef=clf.coef_,intercept=clf.intercept_,
                                 boundary=rule.boundary,tie=rule.tie,threshold=rule.threshold,bid=rule.bid)
                metrics=evaluate(*t,yhat,rev)
                cost=s.miss*metrics['fn']+metrics['fp']+s.review*metrics['load']
                miss=(t[1]&~yhat).sum(1)
                fp=(~t[1]&yhat).sum(1)
                loss=np.where(rev,s.review,s.miss*miss+fp)
                assert abs(loss@t[2]-cost)<1e-9
                keep=~seen if lot else np.ones(len(ut),bool)
                rows.append(dict(panel=panel,seed=seed,kind=kind,primary=primary,method=method,**vars(s),
                                 fp_map=np.average((fp>0)&~rev,weights=t[2]),
                                 miss_cond=metrics['risk']/(1-metrics['load']),
                                 **metrics,cost=cost,clean_cost=np.average(loss[keep],weights=t[2][keep]),
                                 clean_risk=np.average(((miss>0)&~rev)[keep],weights=t[2][keep]),
                                 rare_n=t[1][:,5].sum(),rare_miss=(t[1][:,5]&~yhat[:,5]&~rev).sum()))
                if s==BASE and primary:
                    ref[method]=np.bincount(groups,weights=loss*t[2])*ng
    for name in sorted(ref):
        if name=='Bayes':
            continue
        delta=ref['Bayes']-ref[name]
        draws=np.concatenate([delta[rng.integers(ng,size=(100,ng))].mean(1) for _ in range(10)])
        pairs.append(dict(panel=panel,seed=seed,against=name,mean=delta.mean(),
                          lower=np.quantile(draws,.025),upper=np.quantile(draws,.975)))
    print(panel,seed,flush=True)

if __name__=='__main__':
    rows,pairs=[],[]
    for panel,d,pat in [('Mixed64',Path('results/review/batch64'),'scores_*npz'),
                        ('Mixed256',Path('results/review'),'scores_*npz'),('Lots',OUT,'lot_*npz')]:
        for file in sorted(d.glob(pat)):
            run(panel,file,rows,pairs)
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'extension.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'paired_extension.csv',index=False)
    m=data.query('alpha==.005 and capacity==.1 and review==.25 and miss==10')
    print(m.groupby(['panel','kind','method'])[['risk','load','fn','fp','cost']].mean().round(5))
