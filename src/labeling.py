"""Deterministic label rules for the current cohort and the archived Stage 01."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd

START_YEAR = 2017
END_YEAR = 2021
EXPERIENCE_START = 1994
EXPERIENCE_END = 2025
RECENT_START = 2023
MIN_NEGATIVE_YEARS = 3


def employment_evidence(rows: pd.DataFrame) -> pd.DataFrame:
    """Count direct, routed evidence of own-account or owner-operated work."""
    working = rows["adult"].eq(1) & rows["j1"].isin([1, 2, 3, 4])
    second = working & (rows["j32"].eq(1) | rows["j32_1"].eq(1))
    main_firm = working & rows["j11"].eq(1)
    second_firm = second & rows["j41"].eq(1)
    main_outside = working & rows["j11"].eq(2)
    second_outside = second & rows["j41"].eq(2)
    recent_registration = rows["year"].ge(2024)
    return pd.DataFrame({
        "main_owner_activity": main_firm & rows["j26"].eq(1) & rows["j29"].eq(1),
        "main_own_enterprise": main_firm & rows["j27"].eq(1),
        "main_own_account": main_outside & rows["j29_0"].eq(1),
        "main_registered": working & recent_registration & rows["j11"].isin([3, 4]),
        "second_owner_activity": second_firm & rows["j52"].eq(1) & rows["j55"].eq(1),
        "second_own_enterprise": second_firm & rows["j53"].eq(1),
        "second_own_account": second_outside & rows["j55_0"].eq(1),
        "second_registered": second & recent_registration & rows["j41"].isin([3, 4]),
    }, index=rows.index)


def classify_experience(rows: pd.DataFrame, employment: pd.Series) -> pd.DataFrame:
    """Summarize validated person-years, including the evidence behind each label."""
    years = rows["year"]
    adult = rows["adult"].eq(1)
    attempt = adult & rows["j60_1"].isin([2, 3])
    never = adult & rows["j60_1"].eq(1)
    positive = attempt | employment
    negative_observed = never & rows["j1"].isin([1, 2, 3, 4, 5])
    panel = pd.DataFrame({
        "year": years,
        "first_positive_year": years.where(positive),
        "first_attempt_year": years.where(attempt),
        "last_never_year": years.where(never),
        "first_adult_year": years.where(adult),
        "last_adult_year": years.where(adult),
        "last_observed_negative_year": years.where(negative_observed),
        "n_positive_reports": positive,
        "n_attempt_reports": attempt,
        "n_employment_reports": employment,
        "n_never_reports": never,
        "n_negative_observed_years": negative_observed,
        "n_adult_interviews": adult,
        "n_valid_attempt_responses": never | attempt,
    })
    counts = [column for column in panel if column.startswith("n_")]
    audit = panel.groupby(rows["idind"], sort=False).agg(
        n_observed_years=("year", "size"),
        **{column: (column, "sum") for column in counts},
        **{column: (column, "min") for column in panel if column.startswith("first_")},
        **{column: (column, "max") for column in panel if column.startswith("last_")},
    )
    audit["contradictory"] = audit["last_never_year"].gt(audit["first_attempt_year"])
    positive = audit["n_positive_reports"].gt(0)
    negative = (
        ~positive
        & audit["n_negative_observed_years"].ge(MIN_NEGATIVE_YEARS)
        & audit["last_adult_year"].ge(RECENT_START)
        & audit["last_observed_negative_year"].eq(audit["last_adult_year"])
    )
    corroborated = audit["n_attempt_reports"].gt(0) & audit["n_employment_reports"].gt(0)
    confirmed = negative | audit["n_positive_reports"].ge(2) | corroborated
    audit["y"] = pd.Series(pd.NA, index=audit.index, dtype="Int8").mask(positive, 1).mask(negative, 0)
    audit["label_quality"] = (
        pd.Series("insufficient", index=audit.index, dtype="string")
        .mask(positive, "single_report")
        .mask(confirmed, "confirmed")
        .mask(audit["contradictory"], "contradictory")
    )
    audit["strict_eligible"] = ~audit["contradictory"]
    year_columns = [column for column in audit if column.endswith("_year")]
    audit[year_columns] = audit[year_columns].astype("Int16")
    return audit


@dataclass(frozen=True)
class LabelResult:
    status: str
    y: int | None
    n_positive_reports: int
    first_positive_year: int | None
    n_valid_followups: int
    last_year_value: int | None
    evidence_tier: str


def normalize_code(value: Any) -> int | None:
    """Only verified RLMS codes 1,2,3 qualify; all else missing/invalid."""
    if value is None:
        return None
    try:
        f = float(value)
    except (ValueError, TypeError):
        return None
    if f in (1.0, 2.0, 3.0):
        return int(f)
    return None


def classify_history(
    baseline: Any,
    followup: Mapping[int, Any],
    *,
    last_year: int = END_YEAR,
) -> LabelResult:
    """Classify reporting an *attempt* in an interval, not realized firm creation.

    All result slots are based solely on baseline and years <= last_year.
    A later reversal 2/3->1 makes history inconsistent and excludes it from the
    primary binary learning sample.
    """
    b = normalize_code(baseline)
    if b != 1:
        return LabelResult("excluded", None, 0, None, 0, None, "baseline_unconfirmed")

    years = list(range(START_YEAR, last_year + 1))
    v = {year: normalize_code(followup.get(year)) for year in years}
    reported_attempts = [year for year in years if v[year] in (2, 3)]
    n_valid = sum(value is not None for value in v.values())
    first = min(reported_attempts) if reported_attempts else None
    end_value = v[last_year]

    if first is not None:
        if any(v[y] == 1 for y in years if y > first):
            return LabelResult("uncertain", None, len(reported_attempts), first, n_valid, end_value, "reversal_to_never")
        tier = "repeated" if len(reported_attempts) >= 2 else "single_uncontradicted"
        return LabelResult("positive", 1, len(reported_attempts), first, n_valid, end_value, tier)

    if end_value == 1:
        return LabelResult("negative", 0, 0, None, n_valid, end_value, "last_year_confirmed_never")

    return LabelResult("censored", None, 0, None, n_valid, end_value, "no_last_year_ever_response")
