"""Ordered screening and two simultaneous one-sided binomial constraints."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import expit, logit
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression

PENALTIES = np.unique(np.r_[np.logspace(-1,5,61),2.,50.])
PRICES = np.array([.1,.18,.25,.35,.5,.7,1.,1.5,2.,9.])

@dataclass(frozen=True)
class Scenario:
    miss: float = 10.
    review: float = .25
    alpha: float = .005
    capacity: float = .10
    delta: float = .05

@lru_cache(None)
def limit(n, bound, tail):
    """Greatest count k with P_bound(K<=k) <= tail, or -1."""
    if not (0 < bound < 1 and 0 < tail < 1 and n > 0):
        raise ValueError('Interior probability and positive sample size required')
    k = int(binom.ppf(tail,n,bound))
    return k if binom.cdf(k,n,bound)<=tail else k-1

def fit_scale(p,y,w):
    model=LogisticRegression(C=1.,solver='lbfgs',tol=1e-8)
    model.fit(logit(np.clip(p,1e-7,1-1e-7)).reshape(-1,1),y.ravel(),
              sample_weight=np.repeat(w*len(w),8))
    return float(model.coef_[0,0]),float(model.intercept_[0])

def scale(p,params):
    a,b=params
    return expit(a*logit(np.clip(p,1e-7,1-1e-7))+b)

def action(p,penalty,price):
    """Positive label at equality. A tie with diagnostic review goes to review."""
    return penalty*p>=1-p, np.minimum(penalty*p,1-p).sum(1)>=price

def evaluate(p,y,w,pred,review):
    miss=(y & ~pred).sum(1)
    fp=(~y & pred).sum(1)
    missed=(miss>0)
    auto=~review
    parts=dict(risk=auto & missed,load=review,fn=miss*auto,fp=fp*auto,
               recover=miss*review,clear=fp*review,exposed=review & missed,
               normal_review=review & ~y.any(1))
    return {k:float((v*w).sum()) for k,v in parts.items()}

def costs(arr,s):
    return arr[...,2]*s.miss+arr[...,3]+arr[...,1]*s.review

def grid(p,y,w,prices=PRICES):
    # One sort per penalty, cumulative sums for all diagnostic prices.
    out=np.empty((len(prices),len(PENALTIES),4))
    for i,t in enumerate(PENALTIES):
        pred=t*p>=1-p
        score=np.minimum(t*p,1-p).sum(1)
        order=score.argsort()
        j=np.searchsorted(score[order],prices,side='left')
        missed=(y & ~pred).sum(1)
        extra=(pred & ~y).sum(1)
        a=np.column_stack((missed>0,np.ones(len(y)),missed,extra))*w[:,None]
        c=np.vstack([np.zeros(4),a[order].cumsum(0)])
        out[:,i]=c[j]
        out[:,i,1]=c[-1,1]-c[j,1]
    return out

def referral(p,y,w,kind):
    if kind=='Margin':
        pred=p>=.5
        score=np.minimum(p,1-p).max(1)
    elif kind=='Loss':
        pred=10*p>=1-p
        score=np.minimum(10*p,1-p).sum(1)
    else:
        raise ValueError(kind)
    # Higher index means more referral. Includes no and total review.
    cuts=np.r_[9.,np.geomspace(8,1e-9,180),0.]
    o=score.argsort()
    m=(y & ~pred).sum(1)
    a=np.column_stack((m>0,np.ones(len(y)),m,(pred & ~y).sum(1)))*w[:,None]
    c=np.vstack([np.zeros(4),a[o].cumsum(0)])
    arr=c[np.searchsorted(score[o],cuts)]
    arr[:,1]=c[-1,1]-arr[:,1]
    return arr,cuts,pred,score

def caps(s,n):
    return (limit(n,s.alpha,s.delta/2),limit(n,s.capacity,s.delta/2))

def design(v,s,n):
    # Choose exactly one path without seeing audit scores or labels.
    r,q=caps(s,n)
    cost=costs(v,s)
    good=(v[:,:,0]<=r/n+1e-12)&(v[:,:,1]<=q/n+1e-12)
    if not good.any():
        return len(PRICES)-1
    return int(np.unravel_index(np.argmin(np.where(good,cost,np.inf)),good.shape)[0])

def certify(v,a,s,n):
    """Return the admissible interval and its validation-cost minimizer."""
    r,q=caps(s,n)
    counts=np.rint(a[:,:2]*n).astype(int)
    assert (np.diff(counts[:,0])<=0).all() and (np.diff(counts[:,1])>=0).all()
    ok=np.flatnonzero((counts[:,0]<=r)&(counts[:,1]<=q))
    if not len(ok):
        return None
    return int(ok[0]),int(ok[-1]),int(ok[costs(v,s)[ok].argmin()])
