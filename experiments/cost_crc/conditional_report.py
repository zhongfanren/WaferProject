"""Build a standalone paired comparison from the conditional study CSVs."""
from pathlib import Path

import pandas as pd

from .dependence import DEST


def render():
    frame = pd.read_csv(DEST / "runs.csv")
    old = frame.query("method=='CostCRC'").set_index(["model","seed","scenario","alpha"])
    if len(frame) != 5600 or len(old) != 400 or not old.index.is_unique:
        raise ValueError("Expected all 400 comparisons")
    payload = {
        "runs": frame[["model","method","scenario","seed","alpha","cost","risk","expansion"]],
        "resplits": pd.read_csv(DEST / "resplit_summary.csv"),
        "counts": pd.read_csv(DEST / "classes.csv").groupby(
            ["model","method","label"], as_index=False)[["n","fn","fp"]].sum(),
    }
    page = Path(__file__).with_name("conditional_report.html").read_text(encoding="utf8")
    for name, data in payload.items():
        page = page.replace("{{" + name + "}}", data.to_json(orient="records",double_precision=10))
    (DEST / "report.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    render()
