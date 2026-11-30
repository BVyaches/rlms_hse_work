from src.labeling import classify_history, normalize_code


def test_code_validation():
    assert normalize_code('2') == 2
    assert normalize_code(99) is None
    assert normalize_code('no') is None


def test_baseline_unknown_not_a_negative():
    assert classify_history(None, {2021: 1}).status == 'excluded'
    assert classify_history(2, {2021: 1}).status == 'excluded'


def test_first_ever_attempt_positive():
    r = classify_history(1, {2017: 1, 2018: 2, 2019: 3, 2021: 3})
    assert r.y == 1 and r.first_positive_year == 2018
    assert r.evidence_tier == 'repeated'


def test_single_uncontradicted_attempt_is_positive_but_flagged():
    r = classify_history(1, {2019: 2, 2021: None})
    assert r.y == 1 and r.evidence_tier == 'single_uncontradicted'


def test_reverse_ever_response_is_ambiguous():
    r = classify_history(1, {2018: 2, 2020: 1, 2021: 1})
    assert r.status == 'uncertain' and r.y is None


def test_change_success_not_reverse():
    r = classify_history(1, {2018: 3, 2020: 2, 2021: 3})
    assert r.y == 1


def test_last_year_negative_sufficient_without_three_prior_years():
    r = classify_history(1, {2017: None, 2018: None, 2019: 1, 2020: None, 2021: 1})
    assert r.status == 'negative' and r.y == 0


def test_without_last_year_negative_is_censored_not_zero():
    r = classify_history(1, {2017: 1, 2018: 1, 2019: 1, 2020: 1})
    assert r.status == 'censored' and r.y is None


def test_post_window_reversal_not_used_in_primary_label():
    r = classify_history(1, {2017: 2, 2018: 3, 2021: 3, 2022: 1})
    assert r.y == 1


def test_at_horizon_event_is_positive():
    r = classify_history(1, {2021: 2})
    assert r.y == 1


def test_reversal_stays_uncertain_after_gap_and_another_attempt():
    r = classify_history(1, {2017: 3, 2019: 1, 2021: 2})
    assert r.status == 'uncertain' and r.y is None
    assert r.first_positive_year == 2017 and r.n_positive_reports == 2
    assert r.n_valid_followups == 3 and r.last_year_value == 2


def test_first_attempt_after_horizon_is_diagnostic_only():
    r = classify_history(1, {2021: 1, 2022: 2})
    assert r.y == 0 and r.n_valid_followups == 1
    assert r.n_positive_reports == 0 and r.first_positive_year is None


def test_missing_codes_at_horizon_do_not_confirm_negative():
    for code in (99999997, 99999998, 99999999):
        r = classify_history(1, {2020: 1, 2021: code})
        assert r.status == 'censored' and r.last_year_value is None
