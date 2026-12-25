import json

import numpy as np
import pytest

from traineear import agreement
from traineear.agreement import Case
from traineear.grading import METRICS


def test_ranks_share_the_mean_rank_among_ties():
    assert agreement.ranks([10, 30, 20, 30]).tolist() == [1.0, 3.5, 2.0, 3.5]


def test_spearman_sees_order_not_size():
    assert agreement.spearman([1, 2, 3, 4], [10, 100, 1000, 10000]) == pytest.approx(1.0)
    assert agreement.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert agreement.spearman([1, 2, 3, 4], [5, 5, 5, 5]) is None
    assert agreement.spearman([1, 2], [1, 2]) is None


def test_auc_is_the_chance_a_positive_case_is_higher():
    assert agreement.auc([5, 6], [1, 2, 3]) == 1.0
    assert agreement.auc([1, 2], [5, 6, 7]) == 0.0
    assert agreement.auc([1, 3], [2, 2]) == 0.5
    assert agreement.auc([], [1.0]) is None


def test_exact_p_value_of_a_perfect_split_of_five_against_ten():
    # Of the 3003 ways to pick 5 of 15, only the top five and the bottom five split perfectly.
    p = agreement.auc_p([11, 12, 13, 14, 15], list(range(1, 11)))
    assert p == pytest.approx(2 / 3003)


def test_p_value_of_no_separation_is_one():
    assert agreement.auc_p([1, 3], [2, 2]) == pytest.approx(1.0)


def test_spearman_p_is_small_for_a_perfect_order_and_large_for_noise():
    x = np.arange(15)
    assert agreement.spearman_p(x, x * 2, draws=20_000) < 0.001
    noise = np.random.default_rng(1).normal(size=15)
    assert agreement.spearman_p(x, noise, draws=20_000) > 0.05


def make_cases():
    cases = []
    for i in range(6):
        expert = i >= 4
        reference = {m: 1.0 + i for m in METRICS}
        tracked = {m: 2.0 * (1.0 + i) for m in METRICS}
        tracked["K-08 smoothness (jerk)"] = None if i == 0 else tracked["K-08 smoothness (jerk)"]
        cases.append(
            Case(
                f"case-{i}",
                "expert" if expert else "novice",
                20.0 + i,
                {agreement.REFERENCE: reference, "tracker": tracked},
            )
        )
    return cases


def test_agreement_compares_a_tracker_with_the_reference_per_metric():
    result = agreement.agreement(make_cases(), "tracker", "K-03 ratio", draws=200)
    assert result["cases"] == 6
    assert result["spearman"] == pytest.approx(1.0)
    assert result["median_relative_difference"] == pytest.approx(1.0)
    assert result["median_ratio"] == pytest.approx(2.0)


def test_cases_without_a_value_are_left_out_and_counted():
    result = agreement.agreement(make_cases(), "tracker", "K-08 smoothness (jerk)", draws=0)
    assert result["cases"] == 5
    assert agreement.skill(make_cases(), "tracker", "K-08 smoothness (jerk)", draws=0)["cases"] == 5


def test_skill_reports_separation_and_correlation():
    result = agreement.skill(make_cases(), agreement.REFERENCE, "K-03 ratio", draws=200)
    assert result["experts"] == 2 and result["cases"] == 6
    assert result["auc_expert_higher"] == 1.0
    assert result["auc_p"] == pytest.approx(2 / 15)
    assert result["spearman_with_score"] == pytest.approx(1.0)
    assert result["median_expert"] == pytest.approx(5.5)


def test_report_is_written_with_only_the_named_sources_compared(tmp_path):
    cases = make_cases()
    for c in cases:
        c.metrics["tracker, faster"] = dict(c.metrics["tracker"])
    result = agreement.write_report(
        cases, tmp_path, "tracker", ["a note"], compare=["tracker"], draws=100
    )
    assert list(result["agreement"]) == ["tracker"]
    assert set(result["skill"]) == {agreement.REFERENCE, "tracker", "tracker, faster"}
    assert json.loads((tmp_path / "metrics.json").read_text())["cases"] == 6
    text = (tmp_path / "metrics.md").read_text()
    assert "a note" in text and "K-03 ratio" in text
    assert (tmp_path / "agreement.png").stat().st_size > 0


def test_bootstrap_interval_brackets_the_statistic_and_is_reproducible():
    values = np.random.default_rng(0).normal(10.0, 2.0, size=40)
    mean = lambda i: float(values[i].mean())
    low, high = agreement.bootstrap_interval(mean, len(values), draws=2000)
    assert low < values.mean() < high
    # About two standard errors either side for a mean.
    assert high - low == pytest.approx(4 * values.std() / np.sqrt(40), rel=0.25)
    assert agreement.bootstrap_interval(mean, len(values), draws=2000) == [low, high]


def test_bootstrap_within_strata_keeps_both_groups_in_every_resample():
    values = np.array([1.0, 2.0, 3.0, 10.0, 11.0])
    expert = np.array([False, False, False, True, True])
    seen = []

    def statistic(i):
        seen.append(int(expert[i].sum()))
        return agreement.auc(values[i][expert[i]], values[i][~expert[i]])

    assert agreement.bootstrap_interval(statistic, 5, strata=expert, draws=200) == [1.0, 1.0]
    assert set(seen) == {2}


def test_bootstrap_interval_is_absent_without_resamples_or_values():
    assert agreement.bootstrap_interval(lambda i: 1.0, 5, draws=0) is None
    assert agreement.bootstrap_interval(lambda i: None, 5, draws=50) is None


def test_agreement_and_skill_carry_intervals_and_the_report_shows_them():
    cases = make_cases()
    result = agreement.analyse(cases, draws=200)
    assert result["bootstrap_draws"] == 200
    entry = result["agreement"]["tracker"]["K-03 ratio"]
    assert entry["spearman_ci"][0] <= entry["spearman"] <= entry["spearman_ci"][1]
    assert entry["median_relative_difference_ci"] == [1.0, 1.0]
    skill = result["skill"][agreement.REFERENCE]["K-03 ratio"]
    assert skill["auc_ci"] == [1.0, 1.0]
    assert " to " in agreement.to_markdown(result)
    assert agreement.analyse(cases, draws=0)["skill"]["tracker"]["K-03 ratio"]["auc_ci"] is None
