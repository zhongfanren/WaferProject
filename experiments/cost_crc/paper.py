"""Rebuild the CRC study tables and figure from aggregate counts or local runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SNAPSHOT = Path(__file__).resolve().parents[2] / "reports" / "cost_crc"
MODELS = {"ResNet64": "ResNet-18 (64)", "ResNet256": "ResNet-18 (256)",
          "CNN": "Simple CNN", "Trees": "Extra Trees"}
METHODS = {"Shared": "Shared", "CostCRC": "Base", "Slope": "Slope",
           "ContextShared": "Prob.", "ContextRatio": "Ratio", "Context": "Share"}
SEEDS = (42, 52, 62, 72, 82)
ALPHAS = (.001, .0025, .005, .01, .02)
TARGET = .005
TEST_SIZE = 5549
WEIGHTS = {"Center": 1, "Donut": 1, "Edge-Loc": 1, "Edge-Ring": 1,
           "Loc": 1, "Near-full": 4, "Scratch": 2, "Random": 3}
FIT = ["model", "seed"]
KEY = FIT + ["alpha"]
FILES = ("fits", "classes", "swaps", "repartitions")


def check_grid(frame, **levels):
    """Require one observation per cell, including the model and training seed."""
    dims = {"model": MODELS, "seed": SEEDS, **levels}
    expected = pd.MultiIndex.from_product(dims.values(), names=list(dims))
    index = frame.set_index(list(dims), verify_integrity=True).index
    if len(index) != len(expected) or not index.isin(expected).all():
        raise ValueError(f"Incomplete or unexpected panel for {list(dims)}")
    if frame.isna().any().any():
        raise ValueError("Missing panel values")


def from_results(root):
    """Pair before aggregation. Never export scores, map indices or examples."""
    main = pd.read_csv(root / "conditional/runs.csv").query("scenario == 'main'")
    boundary = pd.read_csv(root / "boundary/runs.csv")
    classes = pd.read_csv(root / "conditional/classes.csv")
    swaps = pd.read_csv(root / "boundary/swaps.csv").query("mode == 'CRC'")
    reps = pd.read_csv(root / "boundary/resplits.csv")
    pair = ["Context", "ContextRatio"]
    check_grid(boundary[KEY + ["method", "mode", "cost", "risk"]],
               alpha=ALPHAS, method=pair, mode=["CRC", "KL95"])
    keys = KEY + ["method"]
    metrics = ["risk", "cost", "any_miss", "fn", "fp"]
    crc = boundary.query("mode == 'CRC'").set_index(keys)[metrics]
    other = main.set_index(keys, verify_integrity=True).loc[crc.index, metrics]
    np.testing.assert_allclose(crc, other, rtol=0, atol=1e-11)

    base = main[(main.alpha == TARGET) & main.method.isin(METHODS)]
    kl = boundary.query("mode == 'KL95' and method == 'Context' and alpha == @TARGET")
    kl = kl.rename(columns={"active": "expansion"}).assign(method="KL95")
    cols = FIT + ["method", *metrics, "expansion"]
    fits = pd.concat([base[cols], kl[cols]], ignore_index=True)
    classes = classes[classes.method.isin(["CostCRC", "Context"])]
    classes = classes[FIT + ["method", "label", "n", "fn", "fp"]]
    swaps = swaps[KEY + ["in_fp", "out_fp", "in_tp", "out_tp", "in_value",
                         "out_value", "cost_diff"]]
    costs = crc.cost.unstack("method")
    delta = costs.Context - costs.ContextRatio
    np.testing.assert_allclose(swaps.cost_diff, delta.loc[swaps.set_index(KEY).index],
                               rtol=0, atol=1e-12)

    check_grid(reps, alpha=ALPHAS, rep=range(100), method=pair, mode=["CRC", "KL95"])
    paired = reps.query("mode == 'CRC'").pivot(index=KEY + ["rep"], columns="method",
                                             values="cost")
    diff = paired.Context - paired.ContextRatio
    summary = diff.groupby(KEY).agg(pairs="size", mean_delta="mean")
    share = reps.query("method == 'Context'")
    counts = (share.risk > share.alpha).groupby([share[k] for k in KEY + ["mode"]]).sum()
    summary = summary.join(counts.unstack("mode").add_suffix("_over")).reset_index()
    return dict(fits=fits, classes=classes, swaps=swaps, repartitions=summary)


def load_snapshot():
    return {k: pd.read_csv(SNAPSHOT / f"{k}.csv", float_precision="round_trip") for k in FILES}


def build(data):
    fits, classes, swaps, reps = (data[k] for k in FILES)
    check_grid(fits, method=[*METHODS, "KL95"])
    check_grid(classes, method=["CostCRC", "Context"], label=WEIGHTS)
    check_grid(swaps, alpha=ALPHAS)
    check_grid(reps, alpha=ALPHAS)
    if not reps.pairs.eq(100).all():
        raise ValueError("Expected 100 paired repartitions per fit and budget")
    for column in ("CRC_over", "KL95_over"):
        if not reps[column].between(0, reps.pairs).all():
            raise ValueError(f"Invalid exceedance count for {column}")
    if not classes.groupby(FIT + ["label"]).n.nunique().eq(1).all():
        raise ValueError("Inconsistent label support")
    cost = classes.fp + 10 * classes.fn * classes.label.map(WEIGHTS)
    by_fit = classes.assign(cost=cost / TEST_SIZE).groupby(FIT + ["method"])
    totals = by_fit[["fn", "fp", "cost"]].sum()
    np.testing.assert_allclose(totals, fits.set_index(FIT + ["method"]).loc[
        totals.index, totals.columns], rtol=0, atol=1e-12)
    change = swaps.in_fp - swaps.out_fp - swaps.in_value + swaps.out_value
    np.testing.assert_allclose(change / TEST_SIZE, swaps.cost_diff, rtol=0, atol=1e-12)
    base = fits.pivot(index=FIT, columns="method", values="cost")
    primary = swaps[swaps.alpha == TARGET].set_index(FIT)
    np.testing.assert_allclose(primary.loc[base.index, "cost_diff"],
                               base.Context - base.ContextRatio, rtol=0, atol=1e-12)

    t = {
        "price": [["Label group", "Weight", "Omission cost", "False alarm cost"]],
        "cost": [["Base learner", *METHODS.values()]],
        "risk": [["Base learner", "Risk", "Any miss", "FN", "FP", "Over", "Expanded"]],
        "swaps": [["Budget", "New FP", "Dropped FP", "New TP", "Dropped TP", "Cost / map"]],
        "stability": [["Base learner", "CRC", "KL95", "Increase", "Risk (KL95)",
                       "CRC over", "KL95 over"]],
        "paired": [["Base learner", *map(str, SEEDS), "Mean (SD)"]],
        "classes": [["Label", "Positive", "Base FN", "Share FN", "Base FP", "Share FP"]],
    }
    for w in sorted(set(WEIGHTS.values())):
        labels = ", ".join(k for k, v in WEIGHTS.items() if v == w)
        t["price"].append([labels, str(w), str(10*w), "1"])
    for model, name in MODELS.items():
        panel = fits[fits.model == model]
        means = panel.groupby("method").mean(numeric_only=True)
        t["cost"].append([name] + [f"{means.loc[m, 'cost']:.4f}" for m in METHODS])
        u = panel[panel.method == "Context"].sort_values("seed")
        v, z = means.loc["Context"], means.loc["KL95"]
        t["risk"].append([name, f"{v.risk:.3%}", f"{v.any_miss:.3%}", f"{v.fn:.1f}",
                          f"{v.fp:,.1f}", f"{(u.risk > TARGET).sum()}/5", f"{u.expansion.sum()}/5"])
        t["paired"].append([name, *[f"{x:.4f}" for x in u.cost],
                            f"{v.cost:.4f} ({u.cost.std():.4f})"])
        r = reps[(reps.model == model) & (reps.alpha == TARGET)]
        t["stability"].append([name, f"{v.cost:.4f}", f"{z.cost:.4f}",
                               f"{z.cost/v.cost-1:.1%}", f"{z.risk:.3%}",
                               f"{r.CRC_over.sum()/r.pairs.sum():.1%}",
                               f"{r.KL95_over.sum()/r.pairs.sum():.1%}"])
    for alpha, rows in swaps.groupby("alpha"):
        counts = [f"{rows[k].sum():,}" for k in ("in_fp", "out_fp", "in_tp", "out_tp")]
        t["swaps"].append([f"{alpha:.2%}", *counts, f"{rows.cost_diff.mean():+.5f}"])
    for label, rows in classes.groupby("label"):
        m = rows.groupby("method")[["n", "fn", "fp"]].sum()
        t["classes"].append([label, f"{m.n.iloc[0]:,}"] + [
            f"{m.loc[k, c]:,}" for c in ["fn", "fp"] for k in ["CostCRC", "Context"]])
    bars = reps.groupby(["alpha", "model"]).mean_delta.mean().unstack()[list(MODELS)]
    return t, bars


def plot(bars, out):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.35, 2.64))
    ax = fig.subplots()
    x = np.arange(len(bars))
    for j, (model, name) in enumerate(MODELS.items()):
        ax.bar(x + (j-1.5)*.19, bars[model], width=.168, label=name,
               color=["#006c68", "#a4501d", "#334d99", "#643676"][j])
    ax.set_xticks(x, [f"{a:.2%}" for a in bars.index])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e6e7", linewidth=.7)
    ax.axhline(0, color="#173b50", lw=.9)
    ax.set_yticks([-.12, -.09, -.06, -.03, 0])
    ax.set_ylim(min(-.126, bars.min().min()*1.05), max(.018, bars.max().max()*1.05))
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.set_xlabel("Target weighted omission risk")
    ax.set_ylabel("Cost difference per map")
    ax.legend(ncol=4, fontsize=8.7, loc="lower center", bbox_to_anchor=(.5, 1),
              frameon=False, columnspacing=1.4, handlelength=1.25)
    fig.subplots_adjust(left=.133, bottom=.22, top=.85, right=.985)
    fig.savefig(out / "budget.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "budget.png", dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Read full local cost_crc results instead")
    parser.add_argument("--out", type=Path, default=Path("results/cost_crc/paper"))
    args = parser.parse_args()
    data = from_results(args.results) if args.results else load_snapshot()
    tables, bars = build(data)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.results:
        for key, df in data.items():
            df.to_csv(out / f"{key}.csv", index=False, lineterminator="\n")
    (out / "tables.json").write_text(json.dumps(tables, indent=2) + "\n", encoding="utf-8")
    bars.to_csv(out / "figure_data.csv")
    plot(bars, out)
    costs = data["fits"].pivot(index=FIT, columns="method", values="cost")
    wins = (costs.Context < costs.CostCRC).sum()
    print(f"Share cheaper than Base in {wins}/{len(costs)} fits. Wrote 7 tables and 1 figure to {out}")


if __name__ == "__main__":
    main()
