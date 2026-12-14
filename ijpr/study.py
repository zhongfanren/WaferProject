"""Run the rank-based study and paired comparisons after ijpr.run."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .run import OUT, load, BASE, OPTIONS
from .policy import evaluate, fit_scale, scale
from .ranks import choose, set_plan, calibrate, Plan

def run(file,panel,cases,pairs,stress,repeat):
    val,audit,test,seen,seed=load(file,panel)
    params=fit_scale(*val[:3])
    v,a,t=[(scale(p,params),y,w) for p,y,w,g in (val,audit,test)]
    rng=np.random.default_rng(seed+2026)
    uv,ua,ut=[rng.random(len(z[0])) for z in (v,a,t)]
    n=len(ua)
    g=test[3]
    ng=g.max()+1
    ref={}
    for s in [BASE]+[x for x in OPTIONS if x!=BASE]:
        if (s.miss,s.review)!=(10.,.25) and (s.alpha,s.capacity)!=(.005,.1):
            continue
        info=dict(panel=panel,seed=seed,**vars(s))
        for name in ['Reserve','Auto','Margin','Entropy','Bayes']:
            plan=choose(*v,uv,s,n) if name=='Reserve' else set_plan(name,s,n)
            rule=calibrate(a[0],a[1],ua,plan)
            pred,rev=rule.apply(t[0],ut)
            m=evaluate(*t,pred,rev)
            cost=s.miss*m['fn']+m['fp']+s.review*m['load']
            cases.append(dict(**info,method=name,**asdict(plan),threshold=rule.threshold,cost=cost,**m))
            if s!=BASE:
                continue
            miss=(t[1]&~pred).sum(1)
            fp=(~t[1]&pred).sum(1)
            loss=np.where(rev,s.review,s.miss*miss+fp)
            ref[name]=np.bincount(g,weights=loss*t[2])*ng
            if name=='Reserve':
                # Save a fully specified inference rule, including the calibration tie key.
                spec={**info,'params':params,**asdict(plan),**asdict(rule)}
                if np.isinf(spec['boundary']):
                    spec['boundary']=None
                (OUT/f'rule_{panel}_{seed}.json').write_text(json.dumps(spec,indent=2,allow_nan=False))
                keep=~seen if seen is not None else np.ones(len(ut),bool)
                stress.append(dict(**info,clean_cost=np.average(loss[keep],weights=t[2][keep]),
                                   clean_risk=np.average(((miss>0)&~rev)[keep],weights=t[2][keep]),
                                   rare_support=t[1][:,5].sum(),rare_fn=(t[1][:,5]&~pred[:,5]&~rev).sum()))
                # Bootstrap audit units, retaining the one representative per lot.
                with np.load(file) as d:
                    if panel=='Lots':
                        full=np.load('data/ijpr_wm.npz')['lot'][d['cal']]
                        # Retain the original random representative per audit lot.
                        assert len(np.unique(full))==n
                for b in range(200):
                    idx=rng.integers(n,size=n)
                    alt=calibrate(a[0][idx],a[1][idx],rng.random(n),plan)
                    h,d=alt.apply(t[0],ut)
                    repeat.append(dict(panel=panel,seed=seed,rep=b,
                                       risk=(((~h&t[1]).any(1)&~d)*t[2]).sum(),load=(d*t[2]).sum()))
    for name in ('Auto','Margin','Entropy','Bayes'):
        delta=ref['Reserve']-ref[name]
        draws=np.concatenate([delta[rng.integers(ng,size=(100,ng))].mean(1) for _ in range(10)])
        pairs.append(dict(panel=panel,seed=seed,against=name,mean=delta.mean(),
                          lower=np.quantile(draws,.025),upper=np.quantile(draws,.975)))
    print(panel,seed,flush=True)

if __name__=='__main__':
    cases,pairs,stress,repeat=[],[],[],[]
    for panel,d,pat in [('Mixed64',Path('results/review/batch64'),'scores_*npz'),
                        ('Mixed256',Path('results/review'),'scores_*npz'),('Lots',OUT,'lot_*npz')]:
        files=sorted(d.glob(pat))
        assert len(files)==5
        for file in files:
            run(file,panel,cases,pairs,stress,repeat)
    for name,rows in [('ranks',cases),('differences',pairs),('stress',stress),('reaudit',repeat)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    m=pd.DataFrame(cases).query('miss==10 and review==.25 and alpha==.005 and capacity==.1')
    print(m.groupby(['panel','method'])[['risk','load','fn','fp','cost','exposed']].mean().round(5))
