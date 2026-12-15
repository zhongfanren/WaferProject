"""Second-round comparison. Run from the repository root after experiments.cost_crc.run."""
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from wafer.cost_crc import calibrate, fit_mapper, probabilities, priority, shares
from wafer.conditional import PatternModel, product_shares, fit_direct, direct_shares, ScoreMapper
from .run import FOLDERS, SEEDS, SCENARIOS, ALPHAS, CLASSES, OUT, load

DEST = OUT / "conditional"
KEY = ["model", "seed", "scenario", "alpha"]
MAIN = ("EconomicShared", "CostCRC", "PatternShared", "PatternProxy", "PatternFull",
        "SlopeShared", "ContextShared")


def estimates(v, z, raw, p, w):
    patterns = PatternModel.fit(z)
    b, q = patterns.infer(p, w)
    direct = direct_shares(fit_direct(v, z, w), raw)
    # The hybrid with original p is an ablation, not necessarily a joint law.
    return dict(Product=product_shares(p, w), Conditional=p*(q/b), Direct=direct,
                PatternFull=q), b


def rules(raw, p, w, mult, estimates, b):
    miss = mult*w
    old = priority(p, w, miss)
    revised = priority(b, w, miss)
    def proxy(r):
        mass = r*w
        return mass / (w + (mass.sum(1, keepdims=True)-mass))
    paths = dict(Shared=(-raw, -np.inf, raw, None),
                 EconomicShared=(np.where(old <= 0, -1., -p), -1., p, None),
                 CostCRC=(old, 0., p, proxy(p)),
                 PatternShared=(np.where(revised <= 0, -1., -b), -1., b, None),
                 PatternProxy=(revised, 0., b, proxy(b)))
    for name, q in estimates.items():
        r = b if name == "PatternFull" else p
        paths[name] = (((1-r)-miss*r)/q, 0., r, q)
    return paths


def panel(model, seed):
    (v, z), (a, y), (t, u) = load(model, seed)
    raw = np.vstack((a, t))
    p = probabilities(fit_mapper(v, z), raw)
    extra = {name: ScoreMapper.fit(v, z, context=flag).predict(raw)
             for name, flag in (("Slope", False), ("Context", True))}
    cache = {}
    for scenario, (w, mult) in SCENARIOS.items():
        if tuple(w) not in cache:
            cache[tuple(w)] = estimates(v, z, raw, p, w)
        paths = rules(raw, p, w, mult, *cache[tuple(w)])
        for name, r in extra.items():
            mass = r*w
            d = priority(r, w, mult*w)
            q = mass / (w + (mass.sum(1, keepdims=True)-mass))
            paths[name] = (d, 0., r, q)
            paths[name+"Shared"] = (np.where(d <= 0, -1., -r), -1., r, None)
            if name == "Context":
                # FavMac Eq. 27 additive ratio adapted to our own CRC target.
                # d/(w*p) = (1-p)/(w*p) - mult. Preserve the economic floor.
                paths["ContextRatio"] = (priority(r, w, mult*w, adjust=False), 0., r, None)
        yield scenario, w, mult, paths, y, u


def collect():
    rows, classes = [], []
    for model in FOLDERS:
        for seed in SEEDS:
            for scenario, w, mult, paths, y, u in panel(model, seed):
                a, t = shares(y, w), shares(u, w)
                n = len(y)
                for method, (s, floor, prob, q) in paths.items():
                    p_mse = ((prob[n:]-u)**2).sum(1).mean()
                    q_mse = ((q[n:]-t)**2).sum(1).mean() if q is not None else np.nan
                    for alpha in ALPHAS:
                        rule = calibrate(s[:n], y, w, alpha, floor=floor)
                        corrected = (1+(a * ~rule.predict(s[:n])).sum())/(n+1)
                        if corrected > alpha+1e-12:
                            raise AssertionError("Invalid correction")
                        pred = rule.predict(s[n:])
                        fn, fp = u & ~pred, ~u & pred
                        risk = (t*fn).sum()/len(u)
                        cost = (fn*(w*mult)+fp).sum()/len(u)
                        rows.append(dict(model=model, seed=seed, scenario=scenario, method=method,
                                         alpha=alpha, cost=cost, risk=risk, corrected=corrected,
                                         expansion=rule.threshold > floor, p_mse=p_mse, q_mse=q_mse,
                                         over=risk > alpha, fn=fn.sum(), fp=fp.sum(),
                                         any_miss=fn.any(1).mean()))
                        if scenario == "main" and alpha == .005:
                            for k, label in enumerate(CLASSES):
                                classes.append(dict(model=model, seed=seed, method=method, label=label,
                                                    n=int(u[:, k].sum()), fn=fn[:, k].sum(), fp=fp[:, k].sum()))
        print(model, "evaluated", flush=True)
    frame = pd.DataFrame(rows)
    base = pd.read_csv(OUT / "runs.csv")
    keys = KEY + ["method"]
    check = frame.merge(base, on=keys, validate="one_to_one")
    if len(check) != len(FOLDERS)*len(SEEDS)*len(SCENARIOS)*len(ALPHAS)*3:
        raise AssertionError("Incomplete baseline panel")
    for col in ("cost", "risk", "corrected"):
        np.testing.assert_allclose(check[col+"_x"], check[col+"_y"], atol=1e-12, rtol=0.)
    for name in MAIN:
        benchmark = frame[frame.method == name][KEY+["cost"]].rename(columns={"cost": "ref"})
        frame = frame.merge(benchmark, on=KEY, validate="many_to_one")
        frame["vs_"+name] = frame.cost - frame.pop("ref")
    DEST.mkdir(exist_ok=True, parents=True)
    frame.to_csv(DEST / "runs.csv", index=False)
    pd.DataFrame(classes).to_csv(DEST / "classes.csv", index=False)
    summary = frame.groupby(["scenario", "alpha", "model", "method"]).agg(
        cost=("cost", "mean"), risk=("risk", "mean"), over=("over", "sum"),
        active=("expansion", "sum"), p_mse=("p_mse", "mean"), q_mse=("q_mse", "mean"),
        delta=("vs_CostCRC", "mean"), wins=("vs_CostCRC", lambda x: (x < 0).sum()))
    summary.to_csv(DEST / "summary.csv")
    print(summary.loc[("main", .005)].round(6).to_string())


if __name__ == "__main__":
    now = perf_counter()
    with threadpool_limits(limits=1):
        collect()
    print("seconds", perf_counter()-now)
