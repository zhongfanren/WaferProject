"""Paired threshold changes on the frozen second-round panel."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from wafer.conditional import ScoreMapper
from wafer.cost_crc import _with_budget, priority, shares, joint_budget
from .run import FOLDERS, SEEDS, OUT, ALPHAS, WEIGHTS, CLASSES, load

DEST = OUT / "boundary"
PRICE = 10 * WEIGHTS
DELTA = .05


def metrics(pred, truth, share):
    fn, fp = truth & ~pred, ~truth & pred
    cost = (fn*PRICE + fp).sum()/len(truth)
    risk = (share*fn).sum()/len(truth)
    return dict(cost=cost, risk=risk, flags=pred.sum()/len(truth),
                fn=int(fn.sum()), fp=int(fp.sum()), any_miss=fn.any(1).mean())


def exchange(a, b, truth, share, mix):
    """A minus B. Account for label swaps, retaining signs and separate counts."""
    added, removed = a & ~b, b & ~a
    if added.any() and removed.any() and mix[added].max() > mix[removed].min() + 1e-10:
        raise AssertionError("Swapped items contradict the mass ordering")
    result = {}
    for name, active in (("in", added), ("out", removed)):
        hits = active & truth
        result[name+"_tp"] = int(hits.sum())
        result[name+"_fp"] = int((active & ~truth).sum())
        result[name+"_value"] = (hits*PRICE).sum()
        result[name+"_share"] = (hits*share).sum()
        result[name+"_mass"] = mix[active].sum()
    n = len(truth)
    result["cost_diff"] = (result["in_fp"]-result["out_fp"]-result["in_value"]+result["out_value"])/n
    result["risk_diff"] = (result["out_share"]-result["in_share"])/n
    return result


def sweep(values, loss, held, truth, mass, budgets):
    """Sort once per split, apply predeclared budgets with the same zero floor."""
    idx = loss > 0
    v = values[idx]
    order = np.argsort(v)[::-1]
    total = np.cumsum(loss[idx][order], dtype=np.longdouble)
    cut = np.r_[v[order], -np.inf][np.searchsorted(total, budgets, side="right")]
    cut = np.where(np.asarray(budgets) < 0, np.inf, np.maximum(0., cut))
    miss = held[None, :, :] > cut[:, None, None]
    risk = (miss * mass).sum(axis=(1, 2))/len(truth)
    cost = ((miss & truth)*PRICE + (~miss & ~truth)).sum(axis=(1, 2))/len(truth)
    return risk, cost


def evaluate(model, seed, runs, swaps, classes, repeats):
    (v, z), (a, y), (t, u) = load(model, seed)
    n = len(a)
    p = ScoreMapper.fit(v, z).predict(np.vstack([a, t]))
    mass = p * WEIGHTS
    mix = WEIGHTS + mass.sum(1, keepdims=True) - mass
    paths = {key: priority(p, WEIGHTS, PRICE, adjust=key == "Context")
             for key in ("Context", "ContextRatio")}
    np.testing.assert_allclose(paths["Context"], paths["ContextRatio"] * mix)
    all_y = np.vstack([y, u])
    losses = shares(all_y, WEIGHTS)
    for alpha in ALPHAS:
        cap = joint_budget(n, alpha, DELTA)
        for mode, budget in (("CRC", (n+1)*alpha-1), ("KL95", cap)):
            key = dict(model=model, seed=seed, alpha=alpha, mode=mode)
            scores, reports = {}, {}
            for method, d in paths.items():
                rule = _with_budget(d[:n], y, WEIGHTS, budget, 0.)
                pred = rule.predict(d[n:])
                emp = (losses[:n] * ~rule.predict(d[:n])).sum()
                if emp > max(0., budget) + 1e-10:
                    raise AssertionError("Calibration budget exceeded")
                scores[method] = metrics(pred, u, losses[n:])
                reports[method] = pred
                runs.append(dict(**key, method=method, **scores[method], n=n, budget=budget,
                                 empirical=emp/n, threshold=rule.threshold, fallback=budget<0,
                                 active=rule.threshold > 0, over=scores[method]["risk"] > alpha))
                if alpha == .005:
                    for k, label in enumerate(CLASSES):
                        classes.append(dict(**key, method=method, label=label,
                                            positives=u[:, k].sum(), fn=(~pred[:, k]&u[:, k]).sum(),
                                            fp=(pred[:, k]&~u[:, k]).sum()))
            x, r = reports.values()
            change = exchange(x, r, u, losses[n:], mix[n:])
            for k in ("cost", "risk"):
                diff = scores["Context"][k] - scores["ContextRatio"][k]
                np.testing.assert_allclose(diff, change[k+"_diff"], atol=1e-12)
            swaps.append(dict(**key, **change))
    # Reuse the previous split stream, including matched calibration indices.
    rng = np.random.default_rng(seed + 4017)
    budgets = [(alpha, mode, budget) for alpha in ALPHAS for mode, budget in
               (("CRC", (n+1)*alpha-1), ("KL95", joint_budget(n, alpha, DELTA)))]
    for rep in range(100):
        ids = rng.permutation(len(all_y))
        ca, te = ids[:n], ids[n:]
        for method, d in paths.items():
            risk, cost = sweep(d[ca], losses[ca], d[te], all_y[te], losses[te],
                               [item[2] for item in budgets])
            for j, (alpha, mode, _) in enumerate(budgets):
                repeats.append(dict(model=model, seed=seed, method=method, rep=rep,
                                    alpha=alpha, mode=mode, cost=cost[j], risk=risk[j],
                                    over=risk[j] > alpha))


def run():
    rows, swaps, classes, reps = [], [], [], []
    for model in FOLDERS:
        for seed in SEEDS:
            evaluate(model, seed, rows, swaps, classes, reps)
        print(model, flush=True)
    keys = ["model","seed","method","alpha"]
    runs = pd.DataFrame(rows)
    ref = pd.read_csv(OUT / "conditional" / "runs.csv").query("scenario=='main'")
    check = runs.query("mode=='CRC'").merge(ref, on=keys, validate="one_to_one")
    assert len(check) == 200
    for col in ["risk", "cost", "fn", "fp"]:
        np.testing.assert_allclose(check[col+"_x"], check[col+"_y"], rtol=0, atol=1e-12)
    repeat = pd.DataFrame(reps)
    old = pd.read_csv(OUT / "conditional" / "resplits.csv")
    paired = repeat.query("alpha==.005 and mode=='CRC'").merge(
        old, on=keys[:3]+["rep"], suffixes=("_new","_old"), validate="one_to_one")
    assert len(paired) == 4000
    for col in ("risk", "cost"):
        np.testing.assert_allclose(paired[col+"_new"], paired[col+"_old"], atol=1e-12, rtol=0.)
    DEST.mkdir(exist_ok=True, parents=True)
    runs.to_csv(DEST / "runs.csv", index=False)
    pd.DataFrame(swaps).to_csv(DEST / "swaps.csv", index=False)
    pd.DataFrame(classes).to_csv(DEST / "classes.csv", index=False)
    repeat.to_csv(DEST / "resplits.csv", index=False)
    summary = runs.groupby(["method","alpha","model","mode"])[["cost","risk","flags","over","active"]].mean()
    print(summary.loc["Context", .005, :, :].round(6).to_string())
    summary.to_csv(DEST / "summary.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
