"""Enumerate the exact joint law of a small multi-label decision problem.

The LP benchmark can randomize. CRC returns deterministic sets given the split.
Only the calibration draw is Monte Carlo. Future risks/costs are summed exactly.
"""
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import expit

from wafer.cost_crc import calibrate, shares, priority
from .train import OUT


def law():
    grid = np.linspace(-2.5, 2.5, 101)
    # Conditional independence given a latent state. After mixing, the last
    # two binary outcomes can be dependent even for fixed observed scores.
    base = np.column_stack((1.3 * grid - 2, -1.4 * grid - 3, .5 * grid - 4))
    shift = np.array([0., 1.8, 2.])
    states = np.array(list(itertools.product((0, 1), repeat=3)))
    def joint(p):
        return np.where(states[None, :, :], p[:, None, :], 1-p[:, None, :]).prod(2)
    mass = (.7 * joint(expit(base)) + .3 * joint(expit(base + shift)))
    np.testing.assert_allclose(mass.sum(1), 1)
    w = np.array([1., 2., 4.])
    p = mass @ states
    q = mass @ shares(states, w)
    return mass, states, w, p, q


def experiment(repeats=400):
    mass, states, w, p, q = law()
    fn = 2 * w
    d = 1 - p - fn * p
    n = len(p)
    alpha = .035
    baseline = (fn * p).sum() / n
    ans = linprog(d.ravel() / n, A_ub=[-q.ravel()/n], b_ub=[alpha-q.sum()/n], bounds=(0, 1))
    if not ans.success:
        raise RuntimeError(ans.message)
    optimum = ans.fun + baseline
    proxy = priority(p, w, fn)
    q_hat = p*w / (w + (p*w).sum(1, keepdims=True) - p*w)
    np.testing.assert_allclose(d / q_hat, proxy)
    rng = np.random.default_rng(43017)
    records = []
    for size in [64, 256, 1024]:
        for rep in range(repeats):
            draws = rng.choice(mass.size, size=size, p=mass.ravel()/n)
            i, j = np.divmod(draws, len(states))
            for method, values, floor, estimate in [
                ("Shared", -p, -np.inf, None), ("OraclePath", d/q, 0., q), ("CostCRC", proxy, 0., q_hat)]:
                rule = calibrate(values[i], states[j], w, alpha, floor=floor)
                pred = rule.predict(values)
                risk = (q * ~pred).sum() / n
                cost = baseline + (d * pred).sum() / n
                bound = np.nan
                if estimate is not None:
                    bound = rule.threshold * (np.abs(q-estimate).sum()/n + alpha - risk)
                    if cost - optimum > bound + 1e-10:
                        raise AssertionError("Cost inequality violated")
                records.append(dict(size=size, repeat=rep, method=method, alpha=alpha,
                                    risk=risk, over=risk > alpha, cost=cost, optimum=optimum,
                                    gap=cost-optimum, upper=bound))
    return pd.DataFrame(records)


if __name__ == "__main__":
    frame = experiment()
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "oracle.csv", index=False)
    print(frame.groupby(["size", "method"])[["risk", "over", "cost", "optimum", "gap", "upper"]].mean().round(6))
