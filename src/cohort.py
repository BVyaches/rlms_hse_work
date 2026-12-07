"""Local cohort construction from the consolidated RLMS Stata file."""

import pandas as pd
import pyreadstat

from src.labeling import EXPERIENCE_END, EXPERIENCE_START, classify_experience, employment_evidence


BASELINE = 2016
ITEMS = [f"j445_{number}" for number in range(1, 25)]
FEATURES = ["age", "h5", "diplom", "j446", *ITEMS]
EMPLOYMENT_CODES = {
    "j1": set(range(1, 6)), "j11": {1, 2, 3, 4}, "j41": {1, 2, 3, 4},
    "j26": {1, 2}, "j29": {1, 2}, "j27": {1, 2},
    "j32": {1, 2}, "j32_1": {1, 2},
    "j52": {1, 2}, "j53": {1, 2}, "j55": {1, 2},
    "j29_0": {1, 2, 3, 4}, "j55_0": {1, 2, 3, 4},
}
J60_CODES = {
    1: "Never tried", 2: "Tried, but nothing came of it", 3: "Tried and succeeded",
    99999997: "DOES NOT KNOW", 99999998: "REFUSES TO ANSWER", 99999999: "NO ANSWER",
}
SPECIAL_CODES = {99999997, 99999998, 99999999}
FIELDS = ["idind", "year", "id_w", "adult", "j60_1", *EMPLOYMENT_CODES, *FEATURES]


def read_panel(path):
    rows, metadata = pyreadstat.read_dta(path, usecols=FIELDS, user_missing=True)
    if set(FIELDS) - set(rows):
        raise ValueError("Missing columns required by the experience protocol.")
    dictionaries = metadata.variable_value_labels
    if dictionaries.get("j60_1") != J60_CODES or any(
        set(dictionaries.get(name, {})) - SPECIAL_CODES != codes
        for name, codes in EMPLOYMENT_CODES.items()
    ):
        raise ValueError("Stata target or employment dictionaries differ from the audit.")
    yes_no = ("j26", "j27", "j29", "j32", "j32_1", "j52", "j53", "j55")
    if any([dictionaries[name][code].strip().lower() for code in (1, 2)] != ["yes", "no"]
           for name in yes_no):
        raise ValueError("Stata yes/no employment labels differ from the audit.")
    for name, phrases in {
        "j11": ("work at an enterprise", "not an enterprise", "registered self-employed", "individual entrepreneurship"),
        "j41": ("work at an enterprise", "not an enterprise", "registered self-employed", "individual entrepreneurship"),
        "j29_0": ("entrepreneurial or individual labor",),
        "j55_0": ("entrepreneurship or individual labor",),
        "j1": ("currently working", "paid leave", "paid leave", "unpaid leave", "not working"),
    }.items():
        if any(phrase not in dictionaries[name][code].lower() for code, phrase in enumerate(phrases, 1)):
            raise ValueError(f"Stata employment meanings differ from the audit for {name}.")
    wave_to_year = {code: int(label) for code, label in dictionaries["id_w"].items()}
    if (
        not rows["year"].between(EXPERIENCE_START, EXPERIENCE_END).all()
        or rows["id_w"].map(wave_to_year).ne(rows["year"]).any()
        or set(rows["year"]) != set(wave_to_year.values())
        or not (rows["idind"].gt(0) & rows["idind"].mod(1).eq(0)).all()
        or rows.duplicated(["idind", "year"]).any()
    ):
        raise ValueError("Invalid or duplicate person-year keys or inconsistent waves.")
    if (
        not rows["adult"].isin([0, 1]).all()
        or (rows["j60_1"].isin([1, 2, 3]) & rows["adult"].ne(1)).any()
        or (rows["year"].lt(2024) & rows[["j11", "j41"]].isin([3, 4]).any(axis=1)).any()
    ):
        raise ValueError("Unexpected adult routes or registration codes in the panel.")
    for name, codes in {**EMPLOYMENT_CODES, "j60_1": set(J60_CODES)}.items():
        observed = rows[name].dropna()
        if not observed.isin(codes | SPECIAL_CODES).all():
            raise ValueError(f"Undocumented survey codes in {name}.")
    for name in ITEMS:
        if set(dictionaries.get(name, {})) - SPECIAL_CODES - {88888888} != {1, 2, 3, 4}:
            raise ValueError(f"Unexpected personality-item scale in {name}.")
    return rows


def baseline_features(baseline):
    age_eligible = baseline["adult"].eq(1) & baseline["age"].ge(20) & baseline["age"].lt(61)
    items_available = baseline[ITEMS].isin([1, 2, 3, 4]).any(axis=1)
    selected = baseline.loc[age_eligible & items_available, FEATURES]
    features = selected.copy()
    for name, codes in {"h5": [1, 2], "diplom": range(1, 7), "j446": range(11),
                        **dict.fromkeys(ITEMS, [1, 2, 3, 4])}.items():
        features[name] = selected[name].where(selected[name].isin(codes))
    features = features.astype({"age": "Float64", **dict.fromkeys(FEATURES[1:], "Int8")})
    funnel = {
        "records_in_2016": len(baseline),
        "adult_age_20_60": int(age_eligible.sum()),
        "cohort_with_personality": len(features),
        "cohort_fractional_age": int(selected["age"].mod(1).ne(0).sum()),
    }
    return features, funnel


def build_cohort(rows):
    baseline = rows.loc[rows["year"].eq(BASELINE)].set_index("idind")
    features, funnel = baseline_features(baseline)
    panel = rows.loc[rows["idind"].isin(features.index)]
    sources = employment_evidence(panel)
    labeling = classify_experience(panel, sources.any(axis=1)).reindex(features.index)
    dataset = features.assign(y=labeling["y"]).reset_index(drop=True)
    audit = labeling.drop(columns="y").reset_index(drop=True)
    return dataset, audit, funnel, panel, sources
