"""Build a standalone offline reader for the paired estimates, without individual images."""
from pathlib import Path

import pandas as pd

from .train import OUT


def render():
    entries = {}
    for key in ("runs", "classes", "resplit_summary", "oracle"):
        data = pd.read_csv(OUT / (key + ".csv"))
        if key == "oracle":
            data = data.groupby(["size", "method"], as_index=False)[["risk", "cost", "optimum", "gap"]].mean()
        entries[key] = data.to_json(orient="records", double_precision=10)
    page = Path(__file__).with_name("report.html").read_text(encoding="utf8")
    for key, value in entries.items():
        page = page.replace("{{" + key + "}}", value.replace("</", "<\\/"))
    (OUT / "report.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    render()
