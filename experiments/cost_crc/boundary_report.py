"""Rebuild a local comparison page without packaging scores or labels."""
from pathlib import Path

import pandas as pd

from .boundary import DEST


def render():
    runs = pd.read_csv(DEST / "runs.csv")
    repeat = pd.read_csv(DEST / "resplits.csv")
    keys = ["model", "alpha", "mode", "method"]
    metrics = ["cost", "risk", "over"]
    assert len(runs) == 400 and len(repeat) == 40000
    assert runs.groupby(keys).size().eq(5).all()
    assert repeat.groupby(keys).size().eq(500).all()
    panels = runs.groupby(keys)[metrics + ["flags", "fallback"]].mean().join(
        repeat.groupby(keys)[metrics].mean(), rsuffix="_rep").reset_index()
    swap = pd.read_csv(DEST / "swaps.csv").groupby(keys[:-1], as_index=False).sum()
    payload = {"panels": panels, "swap": swap,
               "costs": pd.read_csv(DEST / "decomposition.csv"),
               "examples": pd.read_csv(DEST / "continuous.csv")}
    page = Path(__file__).with_name("boundary_report.html").read_text(encoding="utf8")
    for key, data in payload.items():
        page = page.replace("{{" + key + "}}", data.to_json(orient="records", double_precision=12))
    (DEST / "report.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    render()
