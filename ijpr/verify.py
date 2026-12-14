"""Verify exported rules, lot-level counts, edge cases and a continuous null."""
import numpy as np
import pandas as pd
from scipy.stats import beta,binom
from .extension import features
from .run import OUT,load
from .policy import limit,evaluate
from .ranks import Rule,Plan,calibrate
from pathlib import Path
from scipy.special import expit

def replay(spec,views,peers,ties):
    """Frozen policy for a batch. views: (N,8,8), peers: (N,8) or None."""
    f=features(views,peers,'context' if peers is not None else 'stack')
    p=expit(f@spec['coef'].ravel()+spec['intercept'][0]).reshape(-1,8).clip(1e-14,1-1e-14)
    rule=Rule(*[spec[k].item() for k in ['bid','boundary','tie','threshold']])
    return p,rule.apply(p,ties)

def check():
    df=pd.read_csv(OUT/'extension.csv')
    assert np.allclose(df.cost,df.miss*df.fn+df.fp+df.review*df.load)
    for row in df.query("primary and method=='Bayes' and miss==10 and review==.25 and alpha==.005 and capacity==.10").itertuples():
        s=row.seed
        lot=row.panel=='Lots'
        base=Path('results/review')
        if row.panel=='Mixed64':
            base=base/'batch64'
        v,a,t,_,_=load(OUT/f'lot_{s}.npz' if lot else base/f'scores_{s}.npz',row.panel)
        spec=np.load(OUT/f'deploy_{row.panel}_{s}.npz')
        d=np.load(OUT/f'views_{row.panel}_{s}.npz')
        c=np.load(OUT/f'context_{s}.npz') if lot else None
        rng=np.random.default_rng(s+2026)
        rng.random(len(v[0]))
        n=len(a[0])
        k=limit(n,.1,.025)+1
        l=limit(n,.005,.025)+1
        for name,part in [('audit' if lot else 'cal',a),('test',t)]:
            u=rng.random(len(part[0]))
            p,(pred,rev)=replay(spec,d[name],c[name] if lot else None,u)
            if name=='test':
                for key,val in evaluate(p,part[1],part[2],pred,rev).items():
                    assert abs(val-getattr(row,key))<1e-11
            else:
                assert rev.sum()==k-1
                assert ((part[1]&~pred).any(1)&~rev).sum()<=l
                rebuilt=calibrate(p,part[1],u,Plan(10,k,l,10))
                np.testing.assert_allclose([rebuilt.threshold,rebuilt.boundary],[spec['threshold'],spec['boundary']])
    # Ties, empty critical class and zero ranks
    p=np.full((100,8),.5)
    y=np.zeros_like(p,dtype=bool)
    u=np.arange(100)/100
    r=calibrate(p,y,u,Plan(10,7,2,10))
    assert r.apply(p,u)[1].sum()==6 and r.threshold==1/11
    r=calibrate(p,y,u,Plan(10,0,0,10))
    assert r.apply(p,u)[0].all() and not r.apply(p,u)[1].any()
    print('All 15 exported policies reproduced. Costs, ranks and ties checked.')

def simulation():
    # Oracle scores U~Uniform(0,1), T=U^power. For reversed direction T=1-U.
    # In these dependent cases population region probabilities can be evaluated exactly.
    rng=np.random.default_rng(125)
    rows=[]
    for n in [2153,2775]:
        k,l=limit(n,.1,.025)+1,limit(n,.005,.025)+1
        for j,b in [(k,.10),(l,.005)]:
            assert np.isclose(beta.sf(b,j,n+1-j),binom.cdf(j-1,n,b))
            assert binom.cdf(j-1,n,b)<=.025<binom.cdf(j,n,b)
        q=[]
        for _ in range(100):
            u=np.sort(rng.random((200,n)),axis=1)
            review=u[:,k-1]
            q.append(np.column_stack([review,u[:,k+l-1]-review,1-u[:,-l]]))
        z=np.vstack(q)
        for j,direction in [(1,'same'),(2,'opposite')]:
            v=(z[:,0]>.1)|(z[:,j]>.005)
            rows.append(dict(n=n,k=k,l=l,direction=direction,trials=len(z),fail=v.mean(),
                             load=z[:,0].mean(),risk=z[:,j].mean(),
                             bound=binom.cdf(k-1,n,.1)+binom.cdf(l-1,n,.005)))
    pd.DataFrame(rows).to_csv(OUT/'simulation.csv',index=False)
    print(pd.DataFrame(rows))

if __name__=='__main__':
    check()
    simulation()
