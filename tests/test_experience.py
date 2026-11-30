import pandas as pd

from src.cohort import EMPLOYMENT_CODES, FEATURES, ITEMS, build_cohort
from src.eda import partition
from src.labeling import classify_experience, employment_evidence


def wave(person, year, attempt=None, **answers):
    return {
        **dict.fromkeys(EMPLOYMENT_CODES),
        "idind": person, "year": year, "adult": 1, "j1": 5, "j60_1": attempt,
        **answers,
    }


def label(*waves):
    rows = pd.DataFrame(waves)
    return classify_experience(rows, employment_evidence(rows).any(axis=1))


def test_consistent_denials_before_a_positive_are_not_contradictory():
    result = label(wave(1, 1998, 1), wave(1, 2016, 1), wave(1, 2025, 2)).loc[1]
    assert result.y == 1 and result.label_quality == "single_report"
    assert not result.contradictory
    assert result.first_positive_year == 2025


def test_reversal_stays_positive_but_is_excluded_in_strict_cohort():
    result = label(wave(1, 2025, 3), wave(1, 2023, 1), wave(1, 2001, 2)).loc[1]
    assert result.y == 1 and result.label_quality == "contradictory"
    assert result.contradictory and not result.strict_eligible
    assert result.n_positive_reports == 2 and result.first_positive_year == 2001


def test_enough_negative_observation_requires_recent_last_adult_response():
    result = label(
        wave(1, 2016, 1), wave(1, 2018, 1), wave(1, 2023, 1), wave(1, 2025, adult=0),
        wave(2, 2016, 1), wave(2, 2018, 1), wave(2, 2023, 1), wave(2, 2025, 99999998),
        wave(3, 2016, 1), wave(3, 2024, 1), wave(3, 2025, 1, j1=None),
        wave(4, 2016, 1), wave(4, 2018, 1), wave(4, 2022, 1),
        wave(5, 2016, 99999997), wave(5, 2024, 99999999), wave(5, 2025),
    )
    assert result.at[1, "y"] == 0 and result.at[1, "label_quality"] == "confirmed"
    assert result.at[1, "n_adult_interviews"] == 3 and result.at[1, "n_observed_years"] == 4
    assert result.loc[2:, "y"].isna().all()
    assert result.loc[2:, "label_quality"].eq("insufficient").all()
    assert result.at[5, "n_never_reports"] == 0


def test_same_year_attempt_and_employment_are_corroboration_but_count_as_one_wave():
    result = label(wave(1, 2025, 2, j1=1, j11=3)).loc[1]
    assert result.y == 1 and result.label_quality == "confirmed"
    assert result.n_positive_reports == result.n_attempt_reports == result.n_employment_reports == 1


def test_employment_requires_active_evidence_and_valid_questionnaire_routes():
    rows = pd.DataFrame([
        wave(1, 2016, 1, j1=1, j11=1, j26=1),
        wave(2, 2016, 1, j1=1, j11=1, j32=1, j41=1, j52=1),
        wave(3, 2016, 1, j1=1, j11=1, j41=1, j52=1, j55=1),
        wave(4, 2016, 1, j1=1, j11=1, j26=1, j29=1),
        wave(5, 1994, j1=1, j11=1, j27=1),
        wave(6, 2006, 1, j1=1, j11=2, j29_0=1),
        wave(7, 2024, 1, j1=3, j11=2, j32_1=1, j41=4),
        wave(8, 2025, j1=5, j11=4),
        wave(9, 2025, j1=1, j11=4, adult=0),
        wave(10, 2025, j1=1, j11=1, j32=1, j41=1, j52=1, j55=1),
    ])
    assert employment_evidence(rows).any(axis=1).tolist() == [
        False, False, False, True, True, True, True, False, False, True,
    ]
    result = classify_experience(rows, employment_evidence(rows).any(axis=1))
    assert result.at[5, "first_positive_year"] == 1994
    assert result.at[7, "y"] == 1 and not result.at[7, "contradictory"]


def test_cohort_selection_and_feature_allowlist():
    first_item = ITEMS[0]
    rows = pd.DataFrame([
        {**wave(1, 2016, 2), "age": 20, first_item: 4, "j446": 99999998},
        {**wave(1, 2025, 3), "age": 29, first_item: 1, "j446": 10},
        {**wave(2, 2016, 1), "age": 60.5, first_item: 1},
        {**wave(3, 2016, 2), "age": 40, first_item: 88888888},
        {**wave(4, 2016, 2), "age": 61, first_item: 1},
    ]).reindex(columns=["idind", "year", "adult", "j60_1", *EMPLOYMENT_CODES, *FEATURES])
    dataset, audit, funnel, _, _ = build_cohort(rows)
    assert dataset.columns.tolist() == [*FEATURES, "y"]
    assert dataset["age"].tolist() == [20.0, 60.5]
    assert dataset[first_item].tolist() == [4, 1] and dataset["j446"].isna().all()
    assert dataset.at[0, "y"] == 1 and pd.isna(dataset.at[1, "y"])
    assert len(dataset) == len(audit) == funnel["cohort_with_personality"] == 2
    assert audit["n_observed_years"].tolist() == [2, 1]


def test_small_partition_cell_suppresses_complements():
    counts = partition(pd.Series(["low"] * 4 + ["high"] * 20), ["low", "high", "unused"])
    assert counts.isna().all()
    safe = partition(pd.Series(["low"] * 5 + ["high"] * 20, dtype="string"), counts.index)
    assert (pd.DataFrame({"visible": safe, "suppressed": counts}).T.sum(axis=1, min_count=3) / 25).round(2).iloc[0] == 1
