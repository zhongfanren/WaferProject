"""Repeated paired calibration on fixed pooled held-out scores. No refitting per split."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .dependence import panel, DEST, FOLDERS, SEEDS
from wafer.cost_crc import calibrate, shares


def repeat(model, seed, repeats=100):
    scenario, w, mult, paths, y, u = next(panel(model, seed))
    assert scenario == "main"
    rng = np.random.default_rng(seed + 4017)
    truth = np.vstack((y, u))
    loss = shares(truth, w)
    prices = mult*w
    for rep in range(repeats):
        ids = rng.permutation(len(truth))
        ca, te = ids[:len(y)], ids[len(y):]
        cal_y, test_y = truth[ca], truth[te]
        mass = loss[te]
        for method, (s, floor, _, _) in paths.items():
            rule = calibrate(s[ca], cal_y, w, .005, floor=floor)
            pred = rule.predict(s[te])
            risk = (mass * ~pred).sum()/len(te)
            cost = ((test_y & ~pred) * prices + (~test_y & pred)).sum()/len(te)
            yield dict(model=model, seed=seed, rep=rep, method=method, risk=risk,
                       over=risk > .005, cost=cost, active=rule.threshold > floor)


def run():
    rows = []
    for model in FOLDERS:
        for seed in SEEDS:
            rows.extend(repeat(model, seed))
        print(model, "done", flush=True)
    df = pd.DataFrame(rows)
    pair = ["model", "seed", "rep"]
    base = df.query("method=='CostCRC'")[pair+["cost"]].rename(columns={"cost":"baseline"})
    df = df.merge(base, on=pair, validate="many_to_one")
    df["delta"] = df.cost - df.baseline
    DEST.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEST / "resplits.csv", index=False)
    summary = df.groupby(["model", "method"]).agg(
        risk=("risk", "mean"), over=("over", "mean"), cost=("cost", "mean"),
        cost90=("cost", lambda x: x.quantile(.9)), active=("active", "mean"),
        delta=("delta", "mean"), wins=("delta", lambda x: (x < 0).mean()))
    summary.to_csv(DEST / "resplit_summary.csv")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
