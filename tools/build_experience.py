"""Build the local person-level cohort and publish only aggregate EDA."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cohort import build_cohort, read_panel
from src.eda import plot_eda, summarize

ROOT = Path(__file__).resolve().parents[1]


def json_ready(value):
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return json.loads(value.to_json(orient="index"))
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def publish(dataset, audit, funnel, panel, sources):
    stats = summarize(dataset, audit, funnel, panel, sources)
    outputs = ROOT / "outputs"
    derived = ROOT / "data/derived"
    derived.mkdir(parents=True, exist_ok=True)
    plot_eda(stats, outputs / "figures")
    dataset.to_parquet(derived / "cohort.parquet", index=False)
    audit.to_parquet(derived / "cohort_audit.parquet", index=False)
    (outputs / "experience_eda.json").write_text(
        json.dumps(json_ready(stats), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(stats["class_counts"].to_string())
    print(f"Contradictory share of cohort: {stats['contradictory_pct_cohort']}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT / "data/raw/RLMS_IND_1994_2025_eng.dta")
    args = parser.parse_args()
    publish(*build_cohort(read_panel(args.source)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        detail = (
            str(error) if isinstance(error, ValueError)
            and str(error).startswith(("Missing columns", "Stata", "Invalid or duplicate", "Unexpected", "Undocumented"))
            else type(error).__name__
        )
        sys.exit(f"Experience build stopped ({detail}).")
