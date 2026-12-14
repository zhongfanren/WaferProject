"""Check split variability and the price of reserving risk for review errors."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
from .run import load,OUT,BASE
from .verify import replay
from .ranks import calibrate,set_plan,Plan,truth_min
from .policy import caps,evaluate

def process(panel,seed):
    lot=panel=='Lots'
    base=Path('results/review')
    if panel=='Mixed64':
        base=base/'batch64'
    val,a,t,_,_=load(OUT/f'lot_{seed}.npz' if lot else base/f'scores_{seed}.npz',panel)
    ctx=np.load(OUT/f'context_{seed}.npz') if lot else None
    spec=np.load(OUT/f'deploy_{panel}_{seed}.npz')
    images=np.load(OUT/f'views_{panel}_{seed}.npz')
    rng=np.random.default_rng(seed+2026)
    rng.random(len(val[0]))
    n=len(a[0])
    ua,ut=rng.random(n),rng.random(len(t[0]))
    def score(k,u):
        return replay(spec,images[k],ctx[k] if lot else None,u)[0]
    p=score('audit' if lot else 'cal',ua)
    q=score('test',ut)
    rows=[]
    def record(e,method,i,threshold,rev):
        metrics=evaluate(q,t[1],t[2],q>=threshold,rev)
        rows.append(dict(panel=panel,seed=seed,error=e,method=method,rep=i,threshold=threshold,
                         **metrics,front_cost=10*metrics['fn']+metrics['fp']+.25*metrics['load']))
    for e in [0.,.005,.01,.02,.03]:
        s=replace(BASE,alpha=BASE.alpha-e*BASE.capacity)
        rule=calibrate(p,a[1],ua,set_plan('Bayes',s,n))
        record(e,'protected',0,rule.threshold,rule.apply(q,ut)[1])
    score_min=truth_min(p,a[1])
    for share in [.25,.5,.75]:
        h=int(n*share)
        k,l=caps(BASE,h)[1]+1,caps(BASE,n-h)[0]+1
        for i in range(100):
            perm=rng.permutation(n)
            one,two=perm[:h],perm[h:]
            rule=calibrate(p[one],a[1][one],ua[one],Plan(10,k,0,10))
            vals=np.where(rule.apply(p[two],ua[two])[1],np.inf,score_min[two])
            threshold=min(1/11,np.partition(vals,l-1)[l-1]) if l else 0.
            record(0.,f'split{int(100*share)}',i,threshold,rule.apply(q,ut)[1])
    return rows

if __name__=='__main__':
    rows=[]
    for r in pd.read_csv(OUT/'splits.csv').itertuples():
        rows.extend(process(r.panel,r.seed))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'robustness.csv',index=False)
    print(d.groupby(['panel','method','error'])[['risk','load','front_cost']].mean().round(5))
