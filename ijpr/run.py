"""From project root: python -m ijpr.run"""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from .policy import (Scenario, PENALTIES, PRICES, grid, referral, costs, action, evaluate,
                     caps, design, certify, scale, fit_scale)
from experiments.review.eval import shared, dual_path, path_risks, W

OUT=Path('results/ijpr')
BASE=Scenario()
OPTIONS=[Scenario(m,h,a,b) for m,h,a,b in product([2.,10.,50.],[.1,.25,1.],[.0025,.005,.01,.02],[.05,.1,.2])]

def load(file,panel):
    lot=panel=='Lots'
    with np.load(file) as d:
        if lot:
            assert len(np.unique(d['audit_lot']))==len(d['audit'])
            groups=np.load('data/ijpr_wm.npz')['lot']
            assert sum(len(np.unique(groups[d[k]])) for k in ('train','val','cal','test'))==len(np.unique(groups))
        def part(k):
            p=d[k+'_scores'].astype(float)
            y=d[k+'_labels'].astype(bool)
            g=d[k+'_lot'] if lot else np.arange(len(p))
            _,ids,sizes=np.unique(g,return_inverse=True,return_counts=True)
            w=1/(len(sizes)*sizes[ids])
            assert np.isclose(w.sum(),1)
            return p,y,w,ids
        return (part('val'),part('audit' if lot else 'cal'),part('test'),
                d['test_seen'] if lot else None,int(d['seed']))

def run(file,panel,rows,diagnostics,uncertainty):
    val,audit,test,seen,seed=load(file,panel)
    params=fit_scale(*val[:3])
    v,a,t=[(scale(p,params),y,w) for p,y,w,g in (val,audit,test)]
    n=len(a[0])
    V,A=grid(*v),grid(*a)
    print(panel,seed,n,params,flush=True)
    diagnostics.append(dict(panel=panel,seed=seed,slope=params[0],intercept=params[1],
                            n_val=len(v[0]),n_cal=n,n_test=len(t[0]),n_groups=max(test[3])+1,
                            repeated=seen.sum() if seen is not None else 0))
    groups=test[3]
    count=groups.max()+1
    ref={}
    for s in [BASE]+[b for b in OPTIONS if b!=BASE]:
        key=dict(panel=panel,seed=seed,**vars(s),n=n)
        def log(name,pred=None,rev=None,**fields):
            rec=dict(**key,method=name,returned=int(pred is not None),**fields)
            if pred is not None:
                if rev is None:
                    rev=np.zeros(len(pred),bool)
                m=evaluate(*t,pred,rev)
                rec.update(m,cost=m['fn']*s.miss+m['fp']+m['load']*s.review)
                if s==BASE:
                    miss=t[1]&~pred
                    false=~t[1]&pred
                    loss=(miss.sum(1)*s.miss+false.sum(1))*(~rev)+s.review*rev
                    ref[name]=np.bincount(groups,weights=loss*t[2])*count
                    if seen is not None:
                        keep=~seen
                        rec.update(clean_cost=np.average(loss[keep],weights=t[2][keep]),
                                   clean_risk=np.average((miss.any(1)&~rev)[keep],weights=t[2][keep]))
            rows.append(rec)
        def decide(name,price_index):
            price=PRICES[price_index]
            v0,a0=V[price_index],A[price_index]
            cut=certify(v0,a0,s,n)
            if cut is None:
                log(name,price=price)
                return
            lo,hi,j=cut
            pred,rev=action(t[0],PENALTIES[j],price)
            log(name,pred,rev,price=price,penalty=PENALTIES[j],lo=lo,hi=hi,
                cal_miss=round(n*a0[j,0]),cal_ref=round(n*a0[j,1]))
        idx=design(V,s,n)
        decide('Joint',idx)
        decide('NoReview',-1)
        decide('ListPrice',int(np.where(PRICES==s.review)[0][0]))
        log('Economic',*action(t[0],s.miss,s.review))
        log('Fixed',test[0]>=.5)
        if s!=BASE:
            continue
        log('AllReview',test[0]>=.5,np.ones(len(t[0]),bool))
        log('AnyCRC',test[0]>=shared(audit[0],audit[1],s.alpha,True))
        work=dual_path(val[0],val[1],W,True)
        risk=path_risks(work,audit[0],audit[1],W)
        log('WorkCRC',test[0]>=work[np.argmax((n*risk+1)/(n+1)<=s.alpha)])
        for name in ('Margin','Loss'):
            v0,a0,t0=[referral(*data,name) for data in (v,a,t)]
            cut=certify(v0[0],a0[0],s,n)
            if cut is None:
                log(name)
            else:
                lo,hi,j=cut
                log(name,t0[2],t0[3]>=t0[1][j],lo=lo,hi=hi,
                    cal_miss=round(n*a0[0][j,0]),cal_ref=round(n*a0[0][j,1]))
        # Same candidate path without certification; direct incidence of the audit.
        selected=costs(V[idx],s).argmin()
        log('Unaudited',*action(t[0],PENALTIES[selected],PRICES[idx]))
    if 'Joint' in ref:
        rng=np.random.default_rng(seed)
        for name in sorted(ref):
            if name=='Joint':
                continue
            delta=ref['Joint']-ref[name]
            draws=np.concatenate([delta[rng.integers(count,size=(100,count))].mean(1) for _ in range(10)])
            uncertainty.append(dict(panel=panel,seed=seed,against=name,mean=delta.mean(),
                                    lower=np.quantile(draws,.025),upper=np.quantile(draws,.975)))

if __name__=='__main__':
    rows,checks,ci=[],[],[]
    for panel,d,pat in [('Mixed64',Path('results/review/batch64'),'scores_*npz'),
                        ('Mixed256',Path('results/review'),'scores_*npz'),('Lots',OUT,'lot_*npz')]:
        files=sorted(d.glob(pat))
        assert len(files)==5
        for file in files:
            run(file,panel,rows,checks,ci)
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'decisions.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'splits.csv',index=False)
    pd.DataFrame(ci).to_csv(OUT/'paired.csv',index=False)
    main=data.query('miss==10 and review==.25 and alpha==.005 and capacity==.1')
    main.to_csv(OUT/'main.csv',index=False)
    print(main.groupby(['panel','method'])[['returned','risk','load','fn','fp','cost']].mean().round(5))
