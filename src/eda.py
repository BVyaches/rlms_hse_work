"""Disclosure-controlled descriptive tables and plots for the experience cohort."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cohort import FEATURES, ITEMS

CLASSES = ["1", "0", "unknown"]
COLORS = ["#12685d", "#416b9e", "#b28132"]


def partition(values, categories):
    counts = values.value_counts().reindex(categories, fill_value=0).astype("int64")
    return counts if not counts.between(1, 4).any() else counts.astype(float) * np.nan


def percent(counts):
    total = counts.sum()
    return (100 * counts / total).round(2) if total else counts.astype(float) * np.nan


def safe_count(count):
    return int(count) if count == 0 or count >= 5 else None


def category_table(values, labels, categories):
    return pd.DataFrame({label: partition(values[labels.eq(label)], categories) for label in CLASSES})


def summarize(dataset, audit, funnel, panel, sources):
    labels = dataset["y"].astype("string").fillna("unknown")
    joint = labels.mask(audit["contradictory"], "contradictory")
    joint_categories = ["1", "contradictory", "0", "unknown"]
    counts = partition(joint, joint_categories)
    primary = pd.Series([counts["1"] + counts["contradictory"], counts["0"], counts["unknown"]], index=CLASSES)
    strict = pd.Series([counts["1"], counts["0"], counts["unknown"]], index=CLASSES)
    variants = pd.DataFrame({"main": primary, "strict": strict})
    binary = variants.loc[["1", "0"]].sum(min_count=2)
    class_stats = variants.T.assign(
        cohort=variants.sum(min_count=len(CLASSES)),
        binary=binary,
        positive_pct_binary=(100 * variants.loc["1"] / binary).round(2),
    )

    attempt = audit["n_attempt_reports"].gt(0)
    active = audit["n_employment_reports"].gt(0)
    evidence = pd.Series("attempt_only", index=audit.index).mask(active, "employment_only")
    evidence = evidence.mask(attempt & active, "both")
    source_counts = partition(evidence[attempt | active], ["attempt_only", "employment_only", "both"])
    interviews = pd.cut(audit["n_adult_interviews"], [0, 5, 10, 15, 20, 30],
                        labels=["1-5", "6-10", "11-15", "16-20", "21-30"])
    by_interviews = pd.DataFrame({
        name: partition(joint[interviews.eq(name)], joint_categories)
        for name in interviews.cat.categories
    }).T
    total = by_interviews.sum(axis=1, min_count=4)
    strict_total = total - by_interviews["contradictory"]
    by_interviews = by_interviews.assign(
        n=total,
        detected_pct=(100 * (by_interviews["1"] + by_interviews["contradictory"]) / total).round(2),
        strict_detected_pct=(100 * by_interviews["1"] / strict_total).round(2),
        unknown_pct=(100 * by_interviews["unknown"] / total).round(2),
    ).rename(columns={"1": "positive_noncontradictory", "0": "negative"})
    period_labels = ["1994–98", "2000–09", "2010–15", "2016", "2017–21", "2022–25"]
    first_period = pd.cut(audit["first_positive_year"], [1993, 1999, 2009, 2015, 2016, 2021, 2025],
                          labels=period_labels)
    first_counts = partition(first_period, period_labels)
    last = pd.cut(audit["last_adult_year"], [2015, 2016, 2020, 2022, 2025],
                  labels=["2016", "2017–20", "2021–22", "2023–25"])
    last_counts = category_table(last, labels, list(last.cat.categories))
    response = panel["j60_1"].map({
        1: "never", 2: "tried", 3: "tried",
        99999997: "dont_know", 99999998: "refusal", 99999999: "no_answer",
    }).fillna("system_missing")
    adult = panel["adult"].eq(1)
    responses = partition(response[adult], ["never", "tried", "dont_know", "refusal", "no_answer", "system_missing"])
    annual = pd.DataFrame({
        "adult_interviews": adult, "valid_j60": panel["j60_1"].isin([1, 2, 3]),
        "employment_evidence": sources.any(axis=1),
    }).groupby(panel["year"]).sum().map(safe_count)
    employment_sources = {name: safe_count(sources[name].sum()) for name in sources}

    age_band = pd.cut(dataset["age"], [20, 30, 40, 50, 61], right=False,
                      labels=["20–29", "30–39", "40–49", "50–60"])
    sex = dataset["h5"].map({1: "Men", 2: "Women"}).fillna("Missing")
    education = dataset["diplom"].map({
        1: "Secondary or less", 2: "Secondary or less", 3: "Secondary or less",
        4: "Secondary or less", 5: "Vocational", 6: "Higher",
    }).fillna("Missing")
    education_detail = category_table(education, labels, ["Secondary or less", "Vocational", "Higher", "Missing"])
    higher = education.where(education.eq("Higher"), "Other or unreported")
    risk = pd.cut(dataset["j446"], [-1, 3, 6, 10], labels=["0–3", "4–6", "7–10"]).astype("string").fillna("Missing")
    grouped_features = {
        "Age": category_table(age_band, labels, list(age_band.cat.categories)),
        "Sex": category_table(sex, labels, ["Men", "Women", "Missing"]),
        "Education": category_table(higher, labels, ["Higher", "Other or unreported"]),
        "General risk": category_table(risk, labels, ["0–3", "4–6", "7–10", "Missing"]),
    }
    missing = pd.DataFrame({
        name: {
            "valid": int(dataset[name].notna().sum()),
            "missing": int(dataset[name].isna().sum()),
        }
        for name in FEATURES
    }).T
    missing = missing.where(~missing.apply(lambda counts: counts.between(1, 4)).any(axis=1)).astype(float)
    missing["pct_missing"] = (100 * missing["missing"] / missing.sum(axis=1, min_count=2)).round(2)
    item_means = pd.DataFrame({
        label: dataset.loc[labels.eq(label), ITEMS].mean().where(
            dataset.loc[labels.eq(label), ITEMS].count().ge(5)
        ).astype(float).round(2)
        for label in CLASSES
    })
    numeric_profile = {}
    for name in ("age", "j446"):
        values = dataset[name].dropna()
        q1, q3 = values.quantile([.25, .75])
        iqr = q3 - q1
        unusual = (values.lt(q1 - 1.5 * iqr) | values.gt(q3 + 1.5 * iqr)).sum()
        numeric_profile[name] = {
            "q1": float(q1) if len(values) >= 5 else None,
            "q3": float(q3) if len(values) >= 5 else None,
            "iqr_flags": safe_count(unusual) if len(values) >= 5 else None,
        }
    observation = pd.DataFrame({
        label: audit.loc[labels.eq(label), ["n_observed_years", "n_adult_interviews",
                                           "n_valid_attempt_responses"]].median()
        if labels.eq(label).sum() >= 5 else pd.Series(dtype=float)
        for label in CLASSES
    })
    quality = partition(audit["label_quality"], ["confirmed", "single_report", "contradictory", "insufficient"])
    evidence_pre_2016 = int(audit["first_positive_year"].lt(2016).sum())
    all_items = partition(dataset[ITEMS].notna().all(axis=1), [True, False])
    stats = {
        "funnel": funnel, "class_counts": class_stats, "label_quality": quality,
        "contradictory_pct_cohort": round(100 * quality["contradictory"] / len(dataset), 2),
        "positive_sources": source_counts, "employment_positive_person_years": employment_sources,
        "by_adult_interviews": by_interviews, "history_medians_by_class": observation,
        "first_positive_period": first_counts, "last_adult_period_by_class": last_counts,
        "first_positive_before_2016": safe_count(evidence_pre_2016), "annual_coverage": annual,
        "j60_responses_adult_interviews": responses, "feature_missing": missing,
        "all_personality_items_valid": all_items.iloc[0], "numeric_iqr": numeric_profile,
        "feature_distributions": grouped_features, "education_detail": education_detail,
        "personality_item_means": item_means,
    }
    return stats


def plot_detection_by_interviews(table, path):
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    labels = {
        "detected_pct": "Положительные, основная",
        "strict_detected_pct": "Положительные, строгая",
        "unknown_pct": "Неизвестные, основная",
    }
    display = table[list(labels)].rename(columns=labels, index=lambda interval: interval.replace("-", "–"))
    display.plot(ax=axis, marker="o", color=COLORS, ylim=(0, 100))
    axis.set(ylabel="Доля респондентов, %", xlabel="Число взрослых интервью, 1994–2025 гг.")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_eda(stats, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

    def save(figure, name):
        figure.savefig(directory / name, dpi=150, bbox_inches="tight")
        plt.close(figure)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    stats["class_counts"][CLASSES].plot.bar(ax=ax, color=COLORS, rot=0)
    ax.set(title="Experience labels in the main and strict cohorts", ylabel="Respondents")
    save(fig, "01_classes.png")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    stats["positive_sources"].rename(index={"attempt_only": "Attempt only", "employment_only": "Employment only",
                                            "both": "Both"}).plot.bar(ax=ax, color=COLORS, rot=0)
    ax.set(title="Sources of positive labels", ylabel="Respondents")
    save(fig, "02_positive_sources.png")

    plot_detection_by_interviews(stats["by_adult_interviews"], directory / "03_detection_by_interviews.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    stats["first_positive_period"].plot.bar(ax=axes[0], color=COLORS[0], rot=30)
    axes[0].set(title="First positive report", ylabel="Positive respondents")
    stats["last_adult_period_by_class"].apply(percent).plot.bar(ax=axes[1], color=COLORS, rot=30)
    axes[1].set(title="Last adult interview, by label", ylabel="Within-label share (%)")
    save(fig, "04_observation_history.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (name, table) in zip(axes.flat, stats["feature_distributions"].items()):
        table.apply(percent).plot.bar(ax=ax, color=COLORS, rot=0, legend=ax is axes.flat[0])
        ax.set(title=name, ylabel="Within-label share (%)")
    save(fig, "05_baseline_profiles.png")

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    stats["personality_item_means"].rename(index=lambda name: name.removeprefix("j445_")).plot(
        ax=ax, marker="o", color=COLORS, ylim=(1, 4)
    )
    ax.set(title="Personality item means by label", xlabel="J445 item", ylabel="Mean original response (1–4)")
    save(fig, "06_personality_items.png")

    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    stats["feature_missing"]["pct_missing"].plot.bar(ax=ax, color=COLORS[1], rot=60)
    ax.set(title="Missing baseline features after recoding", ylabel="Share of the cohort (%)")
    save(fig, "07_missing_features.png")
