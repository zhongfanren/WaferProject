"""Two order statistics for diagnostic capacity and unconditional automatic omission."""
from dataclasses import dataclass
import numpy as np
from .policy import caps, Scenario

PRIORITY = (1.,3.,10.,30.,100.,300.,1000.,3000.,10000.)
SHARES = (1.,.75,.5,.25,0.)

def priority(p,bid):
    if bid=='margin':
        return np.minimum(p,1-p).max(1)
    if bid=='entropy':
        return -(p*np.log(p)+(1-p)*np.log1p(-p)).sum(1)
    return np.minimum(bid*p,1-p).sum(1)

def truth_min(p,y):
    return np.where(y,p,np.inf).min(1)

def ordering(score,u):
    return np.lexsort((u,-score))

@dataclass(frozen=True)
class Plan:
    bid: object
    rank: int
    miss_rank: int
    price: float

def choose(p,y,w,u,s,n):
    """Design decisions are based exclusively on validation records."""
    r,q=caps(s,n)
    best=np.inf
    selected=None
    for bid in PRIORITY:
        order=ordering(priority(p,bid),u)
        cumulative=w[order].cumsum()
        minima=truth_min(p,y)
        bymin=minima.argsort()
        for share in SHARES:
            k=max(0,round(share*(q+1)))
            if not k and bid!=PRIORITY[0]:
                continue
            take=np.searchsorted(cumulative,k/(n+1),side='right')
            review=np.zeros(len(p),bool)
            review[order[:take]]=True
            weight=w*(~review)
            j=np.searchsorted(weight[bymin].cumsum(),(r+1)/(n+1),side='right')
            cut=min(1/(1+s.miss),minima[bymin[min(j,len(p)-1)]]) if r>=0 else 0.
            pred=p>=cut
            loss=(pred & ~y).sum(1)+s.miss*(~pred & y).sum(1)
            cost=(weight*loss).sum()+s.review*w[review].sum()
            if cost<best:
                selected=Plan(bid,k,r+1,s.miss)
                best=cost
    return selected

@dataclass(frozen=True)
class Rule:
    bid: object
    boundary: float
    tie: float
    threshold: float

    def apply(self,p,u):
        score=priority(p,self.bid)
        return p>=self.threshold,(score>self.boundary)|((score==self.boundary)&(u<self.tie))

def calibrate(p,y,u,plan):
    k,l=plan.rank,plan.miss_rank
    if min(k,l)<0 or k+l>len(p):
        raise ValueError('Invalid order statistic ranks')
    score=priority(p,plan.bid)
    order=ordering(score,u)
    boundary,tie=(score[order[k-1]],u[order[k-1]]) if k else (np.inf,0.)
    vals=truth_min(p,y)[order[k:]]
    cut=min(1/(1+plan.price),np.partition(vals,l-1)[l-1]) if l else 0.
    return Rule(plan.bid,boundary,tie,cut)

def set_plan(method,s,n):
    r,q=caps(s,n)
    if method=='Auto':
        return Plan(1.,0,r+1,s.miss)
    return Plan(dict(Margin='margin',Entropy='entropy',Bayes=s.miss)[method],q+1,r+1,s.miss)
