"""Sensitivity to calibration assignment. Keep network, validation fit and prices fixed."""
import argparse
import numpy as np
import pandas as pd

from wafer.cost_crc import calibrate, fit_mapper, probabilities, priority, shares
from .run import FOLDERS, load, WEIGHTS
from .train import OUT, SEEDS


def repeat(model, seed, repeats):
    (v, z), (a, y), (t, labels) = load(model, seed)
    raw = np.vstack([a, t])
    truth = np.vstack([y, labels])
    probs = probabilities(fit_mapper(v, z), raw)
    w = WEIGHTS
    price = 10 * w
    d = priority(probs, w, price)
    loss = shares(truth, w)
    rng = np.random.default_rng(seed + 4017)
    methods = {"Shared": (-raw, -np.inf), "Mapped": (-probs, -np.inf),
               "EconomicShared": (np.where(d <= 0, -1., -probs), -1.),
               "CostCRC": (d, 0.)}
    for rep in range(repeats):
        ids = rng.permutation(len(raw))
        ca, te = ids[:len(a)], ids[len(a):]
        # Each outcome is additive per label. Only sort calibration labels.
        for method, (values, floor) in methods.items():
            rule = calibrate(values[ca], truth[ca], w, .005, floor=floor)
            pred = rule.predict(values[te])
            risk = (loss[te] * ~pred).sum() / len(te)
            cost = ((truth[te] & ~pred) * price + (~truth[te] & pred)).sum() / len(te)
            yield dict(model=model, seed=seed, repeat=rep, method=method, risk=risk,
                       over=risk > .005, cost=cost, expanded=rule.threshold > floor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    rows = []
    for model in FOLDERS:
        for seed in SEEDS:
            rows.extend(repeat(model, seed, args.repeats))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "resplits.csv", index=False)
    summary = df.groupby(["model", "method"]).agg(
        mean_risk=("risk", "mean"), risk90=("risk", lambda x: x.quantile(.90)),
        over_rate=("over", "mean"), mean_cost=("cost", "mean"),
        cost90=("cost", lambda x: x.quantile(.90)), expanded=("expanded", "mean"))
    print(summary.round(6))
    summary.to_csv(OUT / "resplit_summary.csv")
