"""Paired comparisons. Never use this panel to choose a method for deployment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from wafer.cost_crc import calibrate, fit_mapper, probabilities, priority, shares
from experiments.review.eval import dual_path
from .train import OUT, SEEDS, PARTS

FOLDERS = {"ResNet64": Path("results/review/batch64"), "ResNet256": Path("results/review"),
           "Trees": OUT / "trees", "CNN": OUT / "cnn"}
WEIGHTS = np.array([1., 1., 1., 1., 1., 4., 2., 3.])
SCENARIOS = {"main": (WEIGHTS, 10), "equal": (np.ones(8), 10),
             "low": (WEIGHTS, 2), "high": (WEIGHTS, 50)}
ALPHAS = (.001, .0025, .005, .01, .02)
CLASSES = ("Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random")


def load(model, seed):
    name = f"scores_{seed}.npz"
    with np.load(FOLDERS[model] / name) as data, np.load(FOLDERS["ResNet64"] / name) as ref:
        ids = np.concatenate([data[k] for k in PARTS])
        if int(data["seed"]) != seed or len(ids) != len(np.unique(ids)):
            raise ValueError("Seed mismatch or non-disjoint split")
        for k in PARTS:
            np.testing.assert_array_equal(data[k], ref[k])
            if k != "train":
                np.testing.assert_array_equal(data[k + "_labels"], ref[k + "_labels"])
        return [(data[k + "_scores"].astype(float), data[k + "_labels"].astype(bool))
                for k in PARTS[1:]]


def paths(raw, p, w, miss, work_path):
    # Score-only baselines at exactly the same risk and calibration correction.
    d = priority(p, w, miss)
    # First path index where this label enters. Recalibrate the old validation
    # path for the *same* new per-map risk instead of reusing old thresholds.
    entry = np.column_stack([np.searchsorted(-path, -col, side="left")
                             for path, col in zip(work_path.T, raw.T)])
    return {
        "Fixed": (-raw, None, -.5),
        "Shared": (-raw, -np.inf, None),
        "WorkPath": (entry, 0., None),
        "Mapped": (-p, -np.inf, None),
        "Economic": (d, None, 0.),
        "EconomicShared": (np.minimum(-p, np.where(d <= 0, -1., 0.)), -1., None),
        "Unnormalized": (priority(p, w, miss, adjust=False), 0., None),
        "CostCRC": (d, 0., None),
    }


def evaluate(model, seed, rows, by_class):
    (v, z), (a, y), (t, truth) = load(model, seed)
    mapper = fit_mapper(v, z)
    pa, pt = probabilities(mapper, a), probabilities(mapper, t)
    print(model, seed, "raw macro F1", round(f1_score(truth, t >= .5, average="macro"), 4), flush=True)
    for scenario, (w, mult) in SCENARIOS.items():
        miss = mult * w
        work_path = dual_path(v, z, w, work=True)
        audit = paths(a, pa, w, miss, work_path)
        test = paths(t, pt, w, miss, work_path)
        cal_mass, test_mass = shares(y, w), shares(truth, w)
        for alpha in ALPHAS:
            reference = {}
            for method, (values, floor, fixed) in audit.items():
                test_values = test[method][0]
                valid = fixed is None
                if valid:
                    rule = calibrate(values, y, w, alpha, floor=floor)
                    cal_pred, pred = rule.predict(values), rule.predict(test_values)
                    threshold = rule.threshold
                else:
                    threshold = fixed
                    cal_pred, pred = values <= fixed, test_values <= fixed
                empirical = (cal_mass * ~cal_pred).sum() / len(y)
                corrected = (empirical * len(y) + 1) / (len(y) + 1)
                if valid and corrected > alpha + 1e-12 and not np.isposinf(threshold):
                    raise AssertionError("Infeasible CRC rule")
                fn, fp = truth & ~pred, ~truth & pred
                losses = (test_mass * fn).sum(1)
                cost = (fn * miss + fp).sum(1)
                reference[method] = cost
                key = dict(model=model, seed=seed, scenario=scenario, alpha=alpha, method=method)
                rows.append(dict(**key, crc=valid, ncal=len(y), ntest=len(truth), threshold=threshold,
                                 corrected=corrected, risk=losses.mean(), over=losses.mean() > alpha,
                                 any_miss=fn.any(1).mean(), flags=pred.sum()/len(truth),
                                 fn=fn.sum()/len(truth), fp=fp.sum()/len(truth), cost=cost.mean(),
                                 active=(threshold > 0 if method == "CostCRC" else None),
                                 added=((pred & (test["Economic"][0] > 0)).sum()/len(truth)
                                        if method == "CostCRC" else None)))
                if scenario == "main" and alpha == .005:
                    for k, label in enumerate(CLASSES):
                        by_class.append(dict(**key, label=label, positive=truth[:, k].sum(),
                                             fn=fn[:, k].sum(), fp=fp[:, k].sum()))
            # Pair before summarising. Each split gets its own comparison.
            for row in rows[-len(audit):]:
                for other in ("Shared", "WorkPath", "Mapped", "EconomicShared", "Unnormalized", "Economic"):
                    row["vs_" + other] = (reference[row["method"]] - reference[other]).mean()


def run(models, seeds, folder):
    rows, by_class = [], []
    for model in models:
        for seed in seeds:
            evaluate(model, seed, rows, by_class)
    data = pd.DataFrame(rows)
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "runs.csv", index=False)
    pd.DataFrame(by_class).to_csv(folder / "classes.csv", index=False)
    summary = data.groupby(["scenario", "alpha", "model", "method"]).agg(
        fits=("seed", "size"), risk=("risk", "mean"), over=("over", "sum"),
        cost=("cost", "mean"), any_miss=("any_miss", "mean"), flags=("flags", "mean"),
        fn=("fn", "mean"), fp=("fp", "mean"), vs_shared=("vs_Shared", "mean"),
        wins=("vs_Shared", lambda x: (x < 0).sum()))
    summary.to_csv(folder / "summary.csv")
    print(summary.loc[("main", .005)].round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(FOLDERS), default=list(FOLDERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    full = args.models == list(FOLDERS) and args.seeds == SEEDS
    run(args.models, args.seeds, OUT if full else OUT / "partial")
