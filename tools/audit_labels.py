"""Stage 01. Read the local panel once and publish disclosure-controlled aggregates."""

import csv
import json
import sys
from pathlib import Path

import pandas as pd
import pyreadstat

from src.labeling import END_YEAR, START_YEAR, classify_history

ROOT = Path(__file__).resolve().parents[1]
YEARS = list(range(START_YEAR, END_YEAR + 1))
LATER = list(range(END_YEAR + 1, 2026))
ITEMS = [f"j445_{n}" for n in range(1, 25)]
KEYS = ["idind", "year"]
TARGET = "j60_1"
EXPECTED = {
    1: "Never tried",
    2: "Tried, but nothing came of it",
    3: "Tried and succeeded",
    99999997: "DOES NOT KNOW",
    99999998: "REFUSES TO ANSWER",
    99999999: "NO ANSWER",
}
RESPONSE = {
    1: "never", 2: "tried_unsuccessful", 3: "tried_successful",
    99999997: "dont_know", 99999998: "refusal", 99999999: "no_answer",
}


class Counts:
    def __init__(self):
        self.rows = []

    def add(self, section, group, counts, *, total=None, partition=False):
        if partition:
            total = sum(counts.values())
            if any(0 < n < 5 for n in counts.values()):
                # Avoid revealing a small count from the other members of its partition.
                counts = dict.fromkeys(counts)
        for metric, n in counts.items():
            publish = n == 0 or (n is not None and n >= 5)
            denominator = total if total is not None and total >= 5 else None
            self.rows.append({
                "section": section, "group": group, "metric": metric,
                "n": int(n) if publish else None,
                "denominator": int(denominator) if denominator is not None else None,
                "pct": round(100 * n / denominator, 2) if publish and denominator else None,
            })

    def flags(self, section, group, **flags):
        for metric, flag in flags.items():
            n = int(flag.sum())
            # A displayed numerator must not expose a small complement.
            if 0 < len(flag) - n < 5:
                n = None
            self.add(section, group, {metric: n}, total=len(flag))

    def distribution(self, section, group, values, categories):
        self.add(section, group, {
            str(value): int(values.eq(value).sum()) for value in categories
        }, partition=True)


def response_kind(target, adult):
    kind = target.map(RESPONSE).fillna("other_code")
    kind = kind.mask(target.isna() & adult.eq(0), "no_adult_questionnaire")
    kind = kind.mask(target.isna() & adult.eq(1), "system_missing_adult")
    return kind.mask(target.isna() & ~adult.isin([0, 1]), "system_missing_adult_flag_unknown")


def attrition(audit, baseline, labels, adult, weight):
    groups = {
        "risk_set": labels.notna(),
        "primary_binary": labels.isin(["positive", "negative"]),
        "censored": labels.eq("censored"),
        "uncertain": labels.eq("uncertain"),
        "no_adult_2021": ~adult[2021],
    }
    age = pd.cut(baseline["age"], [19, 29, 39, 49, 60], labels=["20-29", "30-39", "40-49", "50-60"])
    sex = baseline["h5"].map({1: "men", 2: "women"}).fillna("unknown")
    education = baseline["diplom"].map({
        1: "secondary_school_or_below", 2: "secondary_school_or_below",
        3: "secondary_school_or_below", 4: "secondary_school_or_below",
        5: "vocational", 6: "higher",
    }).fillna("unknown")
    personality = baseline[ITEMS].isin([1, 2, 3, 4])
    for name, group in groups.items():
        for dimension, values, categories in [
            ("age", age, age.cat.categories),
            ("sex", sex, ("men", "women", "unknown")),
            ("education", education, ("secondary_school_or_below", "vocational", "higher", "unknown")),
        ]:
            audit.distribution("attrition_" + dimension, name, values[group], categories)
        audit.flags("attrition_coverage", name,
                    big_five_all_24_valid=personality.loc[group].all(axis=1),
                    valid_baseline_weight=weight[group].notna())
    statistics = {}
    for name, group in groups.items():
        weights = weight[group].dropna()
        items = baseline.loc[group, ITEMS].where(personality.loc[group])
        statistics[name] = {
            "age_mean": round(float(baseline.loc[group, "age"].mean()), 2) if group.sum() >= 5 else None,
            "weight_median": round(float(weights.median()), 3) if len(weights) >= 5 else None,
            "weight_iqr": round(float(weights.quantile(.75) - weights.quantile(.25)), 3) if len(weights) >= 5 else None,
            "big_five_item_means": {
                item: round(float(items[item].mean()), 2) if items[item].count() >= 5 else None
                for item in ITEMS
            },
        }
    return statistics


def summarize(rows, meta, audit):
    audit.add("integrity", "file", {
        "rows": len(rows),
        "missing_idind": rows["idind"].isna().sum(),
        "missing_year": rows["year"].isna().sum(),
        "missing_id_w": rows["id_w"].isna().sum(),
        "missing_j60_1_system": rows[TARGET].isna().sum(),
    })
    for code, name in RESPONSE.items():
        audit.flags("file_response", "j60_1", **{name: rows[TARGET].eq(code)})
    wave_year = rows["id_w"].map({k: int(v) for k, v in meta.variable_value_labels["id_w"].items()})
    relevant = rows["year"].between(2016, 2025) | wave_year.between(2016, 2025)
    panel = rows.loc[relevant]
    checks = {
        "missing_or_invalid_key": int((panel["year"].isna() | ~panel["idind"].gt(0)).sum()),
        "duplicate_person_year": int(panel.duplicated(KEYS).sum()),
        "year_wave_mismatch": int(wave_year[relevant].ne(panel["year"]).sum()),
        "undocumented_target_codes": int((panel[TARGET].notna() & ~panel[TARGET].isin(EXPECTED)).sum()),
        "valid_target_without_adult_questionnaire": int(
            (panel[TARGET].isin([1, 2, 3]) & ~panel["adult"].eq(1)).sum()),
    }
    audit.add("integrity", "2016-2025", checks)
    if any(checks.values()) or not set(range(2016, 2026)).issubset(panel["year"]):
        raise ValueError("Panel keys, waves, adult flags or target codes require verification.")

    panel = panel.assign(kind=response_kind(panel[TARGET], panel["adult"]))
    kinds = list(RESPONSE.values()) + [
        "no_adult_questionnaire", "system_missing_adult", "system_missing_adult_flag_unknown", "other_code",
    ]
    for year, wave in panel.groupby("year"):
        audit.distribution("wave_response", str(int(year)), wave["kind"], kinds)
        # Broad margins preserve usable coverage even if the detailed partition is suppressed.
        audit.flags("wave_coverage", str(int(year)), adult=wave["adult"].eq(1),
                    valid_j60_1=wave[TARGET].isin([1, 2, 3]),
                    adult_and_j60_1_system_missing=wave["adult"].eq(1) & wave[TARGET].isna(),
                    refusal=wave[TARGET].eq(99999998))

    baseline_all = panel.loc[panel["year"].eq(2016)].set_index("idind")
    baseline = baseline_all.loc[baseline_all["age"].between(20, 60)]
    risk = baseline.loc[baseline[TARGET].eq(1)]
    audit.add("funnel", "baseline_2016", {
        "all": len(baseline_all), "age_20_60": len(baseline), "age_filter_loss": len(baseline_all) - len(baseline),
        "age_missing": baseline_all["age"].isna().sum(), "risk_set": len(risk),
        "excluded": len(baseline) - len(risk),
    })
    audit.add("baseline_response", "age_20_60", {
        "never": len(risk), "prior_attempt": baseline[TARGET].isin([2, 3]).sum(),
        "unknown": (~baseline[TARGET].isin([1, 2, 3])).sum(),
    }, partition=True)
    audit.flags("baseline_missing", "age_20_60", refusal=baseline[TARGET].eq(99999998),
                explicit_no_answer=baseline[TARGET].eq(99999999), dont_know=baseline[TARGET].eq(99999997),
                no_adult_questionnaire=baseline["adult"].eq(0))

    follow = panel.loc[panel["idind"].isin(risk.index) & panel["year"].gt(2016)].set_index(KEYS)
    answers = follow[TARGET].unstack().reindex(index=risk.index, columns=YEARS + LATER)
    adult = follow["adult"].unstack().reindex_like(answers).eq(1)
    kind = follow["kind"].unstack().reindex_like(answers).fillna("no_person_year_record")
    main = answers[YEARS]
    history = pd.DataFrame([
        vars(classify_history(1, dict(zip(YEARS, row))))
        for row in main.itertuples(index=False, name=None)
    ], index=risk.index)
    labels = history["status"]
    positive = labels.eq("positive")
    negative = labels.eq("negative")
    uncertain = labels.eq("uncertain")
    censored = labels.eq("censored")
    ever = history["n_positive_reports"].gt(0)
    repeated = history["n_positive_reports"].ge(2)
    n_never = main.eq(1).sum(axis=1)
    n_interviews = adult[YEARS].sum(axis=1)
    labeled = positive | negative
    audit.add("primary", "risk_set", {name: labels.eq(name).sum()
              for name in ("positive", "negative", "uncertain", "censored")}, partition=True)
    audit.add("funnel", "primary", {"binary": labeled.sum(), "risk_set_loss": (~labeled).sum()})
    audit.flags("primary", "binary", positive=positive[labeled])
    audit.flags("consistency", "loose_events", reversal=uncertain[ever])
    audit.flags("consistency", "risk_set", reversal=uncertain)
    audit.flags("evidence", "positive", repeated=repeated[positive], single=~repeated[positive])
    audit.distribution("first_attempt", "loose_events", history.loc[ever, "first_positive_year"], YEARS)
    audit.distribution("attempt_reports", "loose_events", history.loc[ever, "n_positive_reports"].clip(upper=3), [1, 2, 3])
    for year in YEARS:
        audit.flags("risk_set_annual", str(year), adult=adult[year], valid=main[year].isin([1, 2, 3]),
                    never=main[year].eq(1), attempt=main[year].isin([2, 3]))

    for name, events, zeros in [
        ("loose_ever", ever, negative),
        ("repeated_ever", repeated, negative),
        ("legacy_03b_ever", ever, negative & n_never.ge(3)),
    ]:
        audit.add("comparison", name, {
            "positive": events.sum(), "negative": zeros.sum(),
            "censored_no_attempt": (censored | (negative & ~zeros)).sum(),
            "single_attempt_unresolved": (ever & ~events).sum(),
        }, partition=True)
        audit.flags("comparison", name, binary=events | zeros)
    audit.flags("comparison", "repeated_ever_positive", primary_uncertain=uncertain[repeated])

    for name, group in {
        "risk_set": labels.notna(), "negative": negative, "censored": censored,
        "positive": positive, "uncertain": uncertain,
    }.items():
        audit.distribution("interviews_2017_2021", name, n_interviews[group], range(6))
        audit.distribution("response_2021", name, kind.loc[group, END_YEAR],
                           kinds + ["no_person_year_record"])
        end_state = kind.loc[group, END_YEAR].replace({
            **{code: "valid" for code in list(RESPONSE.values())[:3]},
            **{code: "invalid_adult_response" for code in kinds[3:]},
            "no_adult_questionnaire": "no_adult_interview",
            "no_person_year_record": "no_adult_interview",
        })
        audit.distribution("coverage_2021", name, end_state, ("valid", "no_adult_interview", "invalid_adult_response"))
    audit.flags("negative_evidence", "negative", one_adult_interview=n_interviews[negative].eq(1),
                one_valid_answer=n_never[negative].eq(1), fewer_than_three_answers=n_never[negative].lt(3))
    audit.flags("censoring", "censored", no_followup_adult=n_interviews[censored].eq(0),
                no_adult_2021=~adult.loc[censored, END_YEAR],
                adult_invalid_2021=adult.loc[censored, END_YEAR],
                any_earlier_never=n_never[censored].ge(1),
                at_least_three_earlier_never=n_never[censored].ge(3))
    end_kind = kind.loc[censored, END_YEAR]
    audit.flags("censoring_2021_detail", "censored",
                no_person_year_record=end_kind.eq("no_person_year_record"),
                only_non_adult_record=end_kind.eq("no_adult_questionnaire"),
                refusal=end_kind.eq("refusal"), dont_know=end_kind.eq("dont_know"),
                explicit_no_answer=end_kind.eq("no_answer"))
    only_to_2020 = pd.Series([
        classify_history(1, dict(zip(YEARS, row)), last_year=2020).status
        for row in main.itertuples(index=False, name=None)
    ], index=risk.index)
    audit.flags("horizon", "censored_2021", negative_at_2020=only_to_2020[censored].eq("negative"))
    audit.flags("horizon", "negative_2021", censored_at_2020=only_to_2020[negative].eq("censored"))

    attempts = main.isin([2, 3])
    reversals = main.eq(1) & attempts.cummax(axis=1)
    first_reversal = reversals.idxmax(axis=1)
    first_positive = history["first_positive_year"]
    gap = pd.DataFrame({year: first_positive.lt(year) & first_reversal.gt(year)
                        for year in YEARS}, index=risk.index)
    audit.distribution("first_reversal", "uncertain", first_reversal[uncertain], YEARS[1:])
    audit.distribution("reversal_reports", "uncertain", reversals.sum(axis=1)[uncertain].clip(upper=3), [1, 2, 3])
    audit.flags("reversal_checks", "uncertain",
                adjacent_waves=first_reversal[uncertain].sub(first_positive[uncertain]).eq(1),
                no_interview_between=(gap & ~adult[YEARS]).any(axis=1)[uncertain],
                no_valid_answer_between=(gap & ~main.isin([1, 2, 3])).any(axis=1)[uncertain],
                complete_five_interviews=n_interviews[uncertain].eq(5))
    prior_attempt = rows.loc[rows["year"].lt(2016) & rows[TARGET].isin([2, 3]), "idind"]
    earlier = pd.Series(risk.index.isin(prior_attempt), index=risk.index)
    audit.flags("prior_history", "risk_set", reported_attempt_before_2016=earlier)
    audit.flags("prior_history", "uncertain", reported_attempt_before_2016=earlier[uncertain])
    audit.flags("prior_history", "positive", reported_attempt_before_2016=earlier[positive])

    for name, group in {"positive": positive, "negative": negative, "uncertain": uncertain, "censored": censored}.items():
        future = answers.loc[group, LATER]
        audit.flags("diagnostic_2022_2025", name, any_adult_interview=adult.loc[group, LATER].any(axis=1),
                    any_valid_response=future.isin([1, 2, 3]).any(axis=1),
                    any_attempt=future.isin([2, 3]).any(axis=1), any_never=future.eq(1).any(axis=1))
    weight = risk["inwgt"].where(risk["inwgt"].gt(0) & risk["inwgt"].lt(99999997))
    return attrition(audit, risk, labels, adult, weight)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / "data/raw/RLMS_IND_1994_2025_eng.dta"
    fields = KEYS + ["id_w", "adult", TARGET, "age", "h5", "diplom", "inwgt", *ITEMS]
    rows, meta = pyreadstat.read_dta(path, usecols=fields, user_missing=True)
    if EXPECTED != meta.variable_value_labels.get(TARGET):
        raise ValueError("J60.1 value labels differ from the verified dictionary.")
    audit = Counts()
    attrition_summary = summarize(rows, meta, audit)
    metadata = {
        name: {
            "label": meta.column_names_to_labels[name].strip(),
            "value_labels": meta.variable_value_labels.get(name, {}),
            "stata_extended_missing": meta.missing_user_values.get(name, []),
        }
        for name in (*KEYS, "id_w", "adult", TARGET)
    }
    output = ROOT / "outputs"
    data = {
        "source": path.name,
        "protocol": {
            "baseline_year": 2016, "baseline_age_inclusive": [20, 60],
            "main_years": YEARS, "diagnostic_years": LATER, "weighted": False,
            "questionnaire_register": "https://www.hse.ru/en/rlms/questionnaires/",
            "positive": 1, "negative": 0, "nonbinary": ["uncertain", "censored", "excluded"],
            "suppression": "Counts of 1-4 and related partition cells are blank.",
            "topcoded_counts": {"attempt_reports": 3, "reversal_reports": 3},
        },
        "metadata": metadata, "attrition_summary": attrition_summary, "counts": audit.rows,
    }
    (output / "label_quality.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    with (output / "label_counts.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=["section", "group", "metric", "n", "denominator", "pct"])
        writer.writeheader()
        writer.writerows(audit.rows)
    print("Stage 01 aggregate tables saved.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        detail = str(error) if type(error) is ValueError and str(error).startswith(
            ("Panel keys", "J60.1 value labels")) else type(error).__name__
        sys.exit(f"Stage 01 stopped: {detail}")
