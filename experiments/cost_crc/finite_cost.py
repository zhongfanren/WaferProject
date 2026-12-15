"""Evaluate a deterministic upper bound on expected excess cost in the known joint law."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

from wafer.cost_crc import calibrate
from .oracle import law
from .dependence import DEST


def upper(v, q, q_est, cap, alpha, n):
    """Uniform observed-state law. d is known here. Choose T using population quantities only."""
    b = ((n+1)*alpha-1)/n
    if b <= 0:
        raise ValueError("Need a positive corrected budget")
    pos = v > 0
    cuts, indices = np.unique(v[pos], return_inverse=True)
    jump = np.bincount(indices.ravel(), weights=q[pos] / len(q))
    atom = jump.max(initial=0.)
    tail = np.r_[np.cumsum(jump[::-1])[::-1][1:], 0.] if jump.size else jump.copy()
    slack = min(alpha, alpha-b+atom+np.sqrt(np.pi*b/(2*n)))
    eq = np.abs(q-q_est).sum()/len(q)
    prob = np.exp(-n*np.maximum(b-tail, 0.)**2/(2*b))
    prob[tail == 0.] = 0.  # last attainable threshold has zero tail
    # Include T=0 for a rule that may already be feasible at its floor.
    prob0 = np.exp(-n*max(b-jump.sum(), 0.)**2/(2*b)) if jump.sum() else 0.
    upper_cost = np.r_[0., cuts]*(eq+slack) + cap*np.r_[prob0, prob]
    j = upper_cost.argmin()
    return dict(bound=min(cap, upper_cost[j]), atom=atom, eq=eq,
                T=np.r_[0., cuts][j], slack=slack)


def experiment(repeats=400):
    mass, states, w, p, q = law()
    fn = 2*w
    d = 1 - p - fn*p
    plug = (p*w)/(w+(p*w).sum(1, keepdims=True)-p*w)
    alpha = .035
    base = (fn*p).sum()/len(p)
    ans = linprog(d.ravel()/len(p), A_ub=[-q.ravel()/len(p)],
                  b_ub=[alpha-q.sum()/len(p)], bounds=(0, 1))
    if not ans.success:
        raise RuntimeError(ans.message)
    rng = np.random.default_rng(43017)
    rows = []
    for n in (64, 256, 1024, 4096):
        # Same draws for both estimators.
        draws = rng.choice(mass.size, size=(repeats, n), p=mass.ravel()/len(p))
        i, j = np.divmod(draws, len(states))
        for name, est in (("Oracle", q), ("Proxy", plug)):
            v = d/est
            info = upper(v, q, est, np.maximum(1, fn).sum(), alpha, n)
            cuts = [calibrate(v[x], states[y], w, alpha, floor=0.).threshold for x, y in zip(i, j)]
            flags = v[None] <= np.asarray(cuts)[:, None, None]
            gaps = (flags*d).sum((1,2))/len(p)-ans.fun
            risk = (~flags*q).sum((1,2))/len(p)
            rows.append(dict(method=name, n=n, repeats=repeats, optimum=base+ans.fun,
                             mean_gap=gaps.mean(), mcse=gaps.std(ddof=1)/np.sqrt(repeats),
                             mean_risk=risk.mean(), **info))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = experiment()
    DEST.mkdir(parents=True, exist_ok=True)
    out.to_csv(DEST / "finite_cost.csv", index=False)
    print(out.round(6).to_string(index=False))
