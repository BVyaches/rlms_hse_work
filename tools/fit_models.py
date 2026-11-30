"""Fit and evaluate Stage 03 using the fixed, local RLMS cohort."""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyreadstat
import sklearn
from threadpoolctl import threadpool_limits

from src.cohort import BASELINE, FEATURES, baseline_features
from src.modeling import SEED, calibration_points, evaluate, make_classifier, validation_threshold

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
DERIVED = ROOT / "data/derived"
SOURCE = ROOT / "data/raw/RLMS_IND_1994_2025_eng.dta"
SPLITS = ("train", "validation", "test")
FRACTIONS = np.array([0.70, 0.15, 0.15])
CANDIDATES = ("logistic", "mlp", "rbf")
MIN_INTERVIEWS = 10


class ProtocolError(ValueError):
    """A safe aggregate diagnostic when cohort or split validation fails."""


def load_cohort(cohort=None):
    if cohort is None:
        cohort = (
            pd.read_parquet(DERIVED / "cohort.parquet", columns=[*FEATURES, "y"]),
            pd.read_parquet(DERIVED / "cohort_audit.parquet", columns=[
                "strict_eligible", "label_quality", "n_adult_interviews", "n_positive_reports",
            ]),
        )
    dataset, audit = cohort
    rows, _ = pyreadstat.read_dta(
        SOURCE, usecols=["idind", "id_h", "year", "adult", *FEATURES], user_missing=True,
    )
    baseline = rows.loc[rows["year"].eq(BASELINE)].set_index("idind")
    features, _ = baseline_features(baseline)
    adult_counts = rows.loc[rows["adult"].eq(1)].groupby("idind").size()
    if (
        not baseline.index.is_unique or not features.index.to_series().gt(0).all()
        or not features.index.to_series().mod(1).eq(0).all()
        or not features.reset_index(drop=True).equals(dataset[FEATURES])
        or not np.array_equal(adult_counts.reindex(features.index), audit["n_adult_interviews"])
        or not np.array_equal(dataset["y"].eq(1).fillna(False), audit["n_positive_reports"].gt(0))
        or not np.array_equal(dataset["y"].isna(), audit["label_quality"].eq("insufficient"))
        or not audit["strict_eligible"].eq(audit["label_quality"].ne("contradictory")).all()
    ):
        raise ProtocolError("Stage 02 files cannot be aligned to the source cohort.")
    dataset = dataset.assign(
        strict=audit["strict_eligible"], interviews=audit["n_adult_interviews"],
        id_h=baseline.loc[features.index, "id_h"].to_numpy(),
    ).set_axis(features.index.astype("int64"))
    known = dataset.loc[dataset["y"].isin([0, 1])].sort_index()
    if (
        known["y"].value_counts().to_dict() != {0: 3881, 1: 3926}
        or known.loc[known["strict"], "y"].value_counts().to_dict() != {0: 3881, 1: 869}
        or int(dataset["y"].isna().sum()) != 2710
        or len(dataset) != 10517
    ):
        raise ProtocolError("Cohort counts differ from the preregistered Stage 03 counts.")
    return known


def class_quotas(n):
    expected = n * FRACTIONS
    counts = np.floor(expected).astype(int)
    largest_remainders = np.argsort(counts - expected, kind="stable")[:n - counts.sum()]
    counts[largest_remainders] += 1
    return counts


def master_split(known):
    """Assign whole shared households, then stratify with single eligible members."""
    rng = np.random.default_rng(SEED)
    partition = pd.Series(-1, index=known.index)
    households = known["id_h"].where(known["id_h"].gt(0))
    shared = households.notna() & households.duplicated(keep=False)
    groups = households[shared].groupby(households[shared]).groups
    for ids, split in zip(groups.values(), rng.choice(3, size=len(groups), p=FRACTIONS)):
        partition.loc[ids] = split
    for label in (0, 1):
        members = known["y"].eq(label)
        quota = class_quotas(int(members.sum()))
        assigned = partition[members & partition.ge(0)].value_counts().reindex(range(3), fill_value=0)
        remaining = quota - assigned.to_numpy()
        if (remaining < 0).any():
            raise ProtocolError("Household allocations exceed a stratification quota.")
        single_ids = rng.permutation(known.index[members & partition.eq(-1)])
        partition.loc[single_ids] = np.repeat(np.arange(3), remaining)
    if (partition.lt(0).any()
            or partition[households.notna()].groupby(households).nunique().gt(1).any()):
        raise ProtocolError("Master split does not preserve person or household membership.")

    result = partition.map(dict(enumerate(SPLITS))).rename("split").to_frame()
    path = DERIVED / "master_split.parquet"
    if path.exists():
        if not pd.read_parquet(path).equals(result):
            raise ProtocolError("Computed partition disagrees with the existing master split.")
    else:
        temporary = path.with_suffix(".tmp.parquet")
        result.to_parquet(temporary)
        temporary.replace(path)
    return result["split"]


def fit(name, train, validation):
    model = make_classifier(name).fit(train[FEATURES], train["y"].astype(int))
    probability = model.predict_proba(validation[FEATURES])[:, 1]
    y = validation["y"].to_numpy(dtype=int)
    threshold = validation_threshold(y, probability)
    return {"pipeline": model, "threshold": threshold}, evaluate(y, probability, threshold)


def assess(artifact, test):
    probability = artifact["pipeline"].predict_proba(test[FEATURES])[:, 1]
    y = test["y"].to_numpy(dtype=int)
    return evaluate(y, probability, artifact["threshold"]), calibration_points(y, probability)


def plot_calibration(calibration, selected):
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"main": "Main test", "interviews_ge_10": "Test · ≥10 adult interviews", "strict": "Strict test"}
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharex=True, sharey=True, layout="constrained")
    for axis, (subset, curves) in zip(axes, calibration.items()):
        axis.plot([0, 1], [0, 1], "--", color="0.65", linewidth=1)
        for name, points in curves.items():
            if points:
                axis.scatter(*np.asarray(points).T, label=name, s=25)
        axis.set(xlim=(0, 1), ylim=(0, 1), title=titles[subset], xlabel="Mean predicted probability")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Observed positive fraction")
    axes[-1].legend(loc="lower right", fontsize="small")
    figure.suptitle(f"Probability calibration · {selected}")
    directory = OUTPUT / "figures"
    directory.mkdir(exist_ok=True)
    figure.savefig(directory / "08_model_calibration.png", dpi=150)
    plt.close(figure)


def main():
    known = load_cohort()
    split = master_split(known)
    main_parts = {part: known.loc[split.eq(part)] for part in SPLITS}
    strict_parts = {part: frame.loc[frame["strict"]] for part, frame in main_parts.items()}
    models = {}
    results = []

    def record(label, part, name, scores):
        results.append({"sample": label, "split": part, "model": name, **scores})

    with threadpool_limits(limits=1):
        validation_ap = {}
        for name in (*CANDIDATES, "constant"):
            models[name], scores = fit(name, main_parts["train"], main_parts["validation"])
            record("main", "validation", name, scores)
            validation_ap[name] = scores["pr_auc_ap"]
        selected = max(CANDIDATES, key=validation_ap.get)
        selected_neural = max(("mlp", "rbf"), key=validation_ap.get)

        for name in (selected, "constant"):
            models[f"strict_{name}"], scores = fit(name, strict_parts["train"], strict_parts["validation"])
            record("strict", "validation", name, scores)

        # Model selection and all thresholds are final before any test predictions.
        calibration = {"main": {}, "interviews_ge_10": {}, "strict": {}}
        test = main_parts["test"]
        observed = test["interviews"].ge(MIN_INTERVIEWS).to_numpy()
        for name in (selected, "constant"):
            artifact = models[name]
            probability = artifact["pipeline"].predict_proba(test[FEATURES])[:, 1]
            y = test["y"].to_numpy(dtype=int)
            for sample, labels, scores in (("main", y, probability),
                                           ("interviews_ge_10", y[observed], probability[observed])):
                record(sample, "test", name, evaluate(labels, scores, artifact["threshold"]))
                calibration[sample][name] = calibration_points(labels, scores)
            scores, points = assess(models[f"strict_{name}"], strict_parts["test"])
            record("strict", "test", name, scores)
            calibration["strict"][name] = points

    OUTPUT.mkdir(exist_ok=True)
    model_dir = OUTPUT / "models"
    model_dir.mkdir(exist_ok=True)
    for name, artifact in models.items():
        joblib.dump(artifact, model_dir / f"{name}.joblib", compress=3)
    pd.DataFrame(results).to_csv(OUTPUT / "model_metrics.csv", index=False, float_format="%.6f")
    split_counts = {
        sample: {part: {"n": len(frame), "positive": int(frame["y"].sum())} for part, frame in parts.items()}
        for sample, parts in (("main", main_parts), ("strict", strict_parts))
    }
    summary = {
        "seed": SEED, "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "pandas_version": pd.__version__, "features": FEATURES, "selected_model": selected,
        "selected_neural_model": selected_neural, "main_mlp_epochs": models["mlp"]["pipeline"][-1].n_iter_,
        "min_adult_interviews": MIN_INTERVIEWS, "split_counts": split_counts,
        "calibration": calibration, "metrics": results,
    }
    plot_calibration(calibration, selected)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Stage 03 complete. Selected model by validation AP: {selected}.")


if __name__ == "__main__":
    try:
        main()
    except ProtocolError as error:
        sys.exit(f"Stage 03 stopped: {error}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        sys.exit(f"Stage 03 stopped ({type(error).__name__}).")
