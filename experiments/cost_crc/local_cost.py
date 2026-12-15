"""Exact population decomposition, finite-law convolution and crossing bounds."""
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.special import logsumexp

from wafer.cost_crc import shares
from .oracle import law
from .boundary import DEST

SCALE = 420  # lcm(1,...,7), for simulator weights 1, 2, 4
ALPHA = Fraction(7, 200)


def fractional_optimum(d, q, alpha):
    """Uniform discrete states, randomisation at the boundary allowed."""
    x = np.asarray(d <= 0, float)
    need = (q*(1-x)).sum() - len(d)*alpha
    if need <= 0:
        return x, 0.
    ix = np.flatnonzero((d > 0) & (q > 0))
    ratio = d.flat[ix]/q.flat[ix]
    order = np.argsort(ratio)
    for j in order:
        i = ix[j]
        x.flat[i] = min(1., need/q.flat[i])
        need -= x.flat[i]*q.flat[i]
        if need <= 1e-14:
            return x, ratio[j]
    raise AssertionError("Infeasible fractional problem")


def crossing(pmf, n, limit):
    """Bounds for P(sum of iid integer losses > limit), plus numerical convolution."""
    if limit < 0:
        return 1., 1., 1.
    values = np.flatnonzero(pmf)
    if values[-1]*n <= limit:
        return 0., 0., 0.
    if values[0]*n > limit:
        return 1., 1., 1.
    # Every point on the finite grid yields a valid Chernoff bound.
    theta = np.r_[0., np.geomspace(.00001, 32, 240)] / SCALE
    def prob(sign, endpoint):
        grid = sign*theta[:, None]
        log_moment = logsumexp(np.log(pmf[values]) + grid*values, axis=1)
        return np.exp(min(0., (n*log_moment-grid[:, 0]*endpoint).min()))
    lower, upper = 1-prob(-1, limit), prob(1, limit+1)
    if upper-lower < 1e-11:
        return lower, (lower+upper)/2, upper
    # Truncation is exact in real arithmetic because losses are nonnegative.
    ans = np.array([1.])
    base = pmf[:limit+1]
    count = n
    while count:
        if count & 1:
            ans = fftconvolve(ans, base)[:limit+1]
        count //= 2
        if count:
            base = fftconvolve(base, base)[:limit+1]
    numerical = np.clip(1-ans.sum(), 0., 1.)
    if not lower-1e-8 <= numerical <= upper+1e-8:
        raise AssertionError("Convolution outside crossing bounds")
    return lower, numerical, upper


def inclusion(v, mass, states, w, n, alpha):
    """Each positive cost ratio is reached iff its immediate left limit fails."""
    fractions = shares(states, w) * SCALE
    np.testing.assert_allclose(fractions, fractions.round(), atol=1e-10, rtol=0.)
    units = fractions.round().astype(int)
    limit = int(np.floor(((n+1)*alpha-1)*SCALE))
    probabilities = np.ones((3, *v.shape))
    for cut in np.unique(v[v > 0]):
        totals = (v >= cut).astype(int) @ units.T
        pmf = np.bincount(totals.ravel(), weights=mass.ravel()/len(v), minlength=SCALE+1)
        pmf /= pmf.sum()
        probabilities[:, v == cut] = np.array(crossing(pmf, n, limit))[:, None]
    return probabilities


def experiment():
    mass, states, w, p, q = law()
    d = 1-p-2*w*p
    opt, lam = fractional_optimum(d, q, float(ALPHA))
    residual = d-lam*q
    proxy = p*w/(w + (p*w).sum(1, keepdims=True)-p*w)
    old = pd.read_csv(DEST.parent/"conditional"/"finite_cost.csv")
    rows = []
    for name, est in (("Oracle", q), ("Proxy", proxy)):
        for n in (64, 256, 1024, 4096):
            lo, x, hi = inclusion(d/est, mass, states, w, n, ALPHA)
            excess = (d*(x-opt)).sum()/len(d)
            risk = (q*(1-x)).sum()/len(d)
            distance = (np.abs(residual)*np.abs(x-opt)).sum()/len(d)
            reserve = lam*(float(ALPHA)-risk)
            np.testing.assert_allclose(excess, distance+reserve, atol=1e-10)
            upper = (d*(np.where(d >= 0, hi, lo)-opt)).sum()/len(d)
            lower = (d*(np.where(d >= 0, lo, hi)-opt)).sum()/len(d)
            row = old.query("method==@name and n==@n").iloc[0]
            assert lower-1e-8 <= excess <= upper+1e-8
            rows.append(dict(method=name, n=n, multiplier=lam, risk=risk, local=distance,
                             reserve=reserve, gap=excess, old_bound=row.bound,
                             crossing_lower=max(0., lower), crossing_upper=upper,
                             previous_mc=row.mean_gap, previous_se=row.mcse))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    data = experiment()
    data.to_csv(DEST / "decomposition.csv", index=False)
    print(data.round(7).to_string(index=False))
