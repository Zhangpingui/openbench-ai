"""What one more solved task buys, using the same tasks for quality and cost."""

from __future__ import annotations

import json
import math
import sys
from itertools import product

import pytest

import _verdict_examples as ex
from openbench import ExperimentManager
from openbench.cost_difference import MIN_TASKS, cost_difference
from openbench.spend import TaskCost, task_costs
from openbench.verdict import decide, outcomes_from_arms
from openbench.worth import net_benefit


def price(amount, *, estimated=False, failed=0):
    return TaskCost(amount, frozenset({"USD"}), estimated, failed=failed)


def compare(a, b, costs_a, costs_b, value=1, **options):
    settings = {"arm_a": "a", "arm_b": "b", "task_ids": list(a), "resamples": 500, **options}
    return net_benefit(a, b, costs_a=costs_a, costs_b=costs_b, value_per_solved=value, **settings)


def test_net_benefit_uses_the_same_tasks_once_in_both_terms():
    a = {"a": 1, "b": 0, "c": 0, "other": 1}
    b = {"c": 1, "b": 1, "a": 0, "other": 0}
    ca = {"a": price(1), "b": price(2), "c": price(1)}
    cb = {"c": price(2), "b": price(3, estimated=True), "a": price(2)}
    row = compare(a, b, ca, cb, value=6, task_ids=["c", "a", "a", "b"])
    # A alone solved a, B alone solved b and c. The three net gains are -7, 5 and 5.
    assert row["nmb"] == 1
    assert row["tasks"] == 3 and row["tasks_left_out"] == 0
    assert row["value_per_solved"] == 6 and row["currency"] == "USD"
    assert row["covers"] == "answers" and row["estimated_tokens_for"] == ["b"]
    assert row["decision"] == "not_settled" and row["interval"] is None
    assert row["unavailable_reason"] == "few_tasks"
    assert json.loads(json.dumps(row, allow_nan=False)) == row


def tasks(n=MIN_TASKS):
    # B solves half the tasks A misses, for one extra dollar per task.
    ids = [f"t{i:03d}" for i in range(n)]
    return (
        dict.fromkeys(ids, 0),
        {task: i % 2 for i, task in enumerate(ids)},
        dict.fromkeys(ids, price(1)),
        dict.fromkeys(ids, price(2)),
    )


@pytest.mark.parametrize(("value", "mean", "decision"), [
    (4, 1, "worth_it"), (1, -0.5, "not_worth_it"), (2, 0, "not_settled"),
])
def test_only_a_range_clear_of_zero_settles_it(value, mean, decision):
    row = compare(*tasks(), value=value)
    assert row["nmb"] == mean
    assert row["decision"] == decision and row["unavailable_reason"] is None
    low, high = row["interval"]
    assert low < mean < high and row["confidence_level"] == 0.95
    assert (low > 0) == (mean > 0) and (high < 0) == (mean < 0)
    assert row["method"] and row["resamples"] == 500


def test_keep_the_pairing_between_quality_and_cost():
    a, b, ca, _ = tasks()
    # Charge exactly one dollar for each extra success. The gain is zero on every task.
    matched = {t: price(1 + b[t]) for t in b}
    opposite = {t: price(2 - b[t]) for t in b}
    flat = compare(a, b, ca, matched)
    varied = compare(a, b, ca, opposite)
    assert flat["nmb"] == varied["nmb"] == 0
    assert flat["interval"] is None and flat["unavailable_reason"] == "same_on_every_task"
    assert varied["interval"][0] < 0 < varied["interval"][1]


def test_swapping_models_negates_the_range_and_reverses_the_decision():
    a, b, ca, cb = tasks()
    row = compare(a, b, ca, cb, analysis_seed=7)
    assert row == compare(a, dict(reversed(b.items())), ca, cb, task_ids=list(reversed(a)), analysis_seed=7)
    swapped = compare(b, a, cb, ca, arm_a="b", arm_b="a", analysis_seed=7)
    assert row["nmb"] == -swapped["nmb"]
    assert swapped["interval"] == [-v for v in reversed(row["interval"])]
    assert (row["decision"], swapped["decision"]) == ("not_worth_it", "worth_it")
    assert compare(a, b, ca, cb, analysis_seed=8)["interval"] != row["interval"]


def test_at_zero_value_get_the_negative_of_the_cost_difference():
    a, b, ca, cb = tasks()
    for i, t in enumerate(cb):
        cb[t] = price(i / 100)
    actual = compare(a, b, ca, cb, value=0, analysis_seed=23)
    costs = cost_difference(ca, cb, arm_a="a", arm_b="b", task_ids=a, analysis_seed=23, resamples=500)
    assert actual["nmb"] == -costs["difference"]
    assert actual["interval"] == [-v for v in reversed(costs["interval"])]
    assert actual["decision"] == "worth_it"


def test_no_decision_from_too_few_tasks_or_too_few_different_tasks():
    few = compare(*tasks(MIN_TASKS - 1))
    assert few["unavailable_reason"] == "few_tasks"
    a, b, ca, cb = tasks()
    sparse = compare(a, {t: int(t == "t000") for t in a}, ca, cb)
    assert sparse["unavailable_reason"] == "too_few_differ"
    flat = compare(a, a, ca, cb)
    for row in (few, sparse, flat):
        assert row["decision"] == "not_settled" and row["interval"] is None


@pytest.mark.parametrize("value", [-1, True, math.nan, math.inf, "3", None])
def test_value_must_be_a_finite_nonnegative_number_even_with_no_tasks(value):
    with pytest.raises(ValueError, match="value_per_solved"):
        compare({}, {}, {}, {}, value=value)


def test_reject_non_binary_scores_and_invalid_costs():
    a, b, ca, cb = tasks()
    with pytest.raises(ValueError, match="t001"):
        compare(a, {**b, "t001": 0.5}, ca, cb)
    for amount in (math.nan, math.inf, -0.01, True):
        with pytest.raises(ValueError, match="t001"):
            compare(a, b, ca, {**cb, "t001": price(amount)})
    with pytest.raises(ValueError, match="arm"):
        compare(a, b, ca, cb, arm_b="a")
    with pytest.raises(ValueError, match="resamples"):
        compare(a, b, ca, cb, resamples=0)
    with pytest.raises(TypeError, match="analysis_seed"):
        compare({}, {}, {}, {}, analysis_seed=True)


def test_unknown_costs_exclude_the_whole_task_and_withhold_the_range():
    a, b, ca, cb = tasks(82)
    del ca["t080"]
    cb["t081"] = TaskCost(None, frozenset(), False, unpriced=1)
    row = compare(a, b, ca, cb)
    assert row["tasks"] == 80 and row["tasks_left_out"] == 2
    assert row["nmb"] == -0.5
    assert row["answers_missing"] == [
        {"arm_id": "a", "failed": 1, "cost_unknown": 0},
        {"arm_id": "b", "failed": 0, "cost_unknown": 1},
    ]
    assert (row["interval"], row["decision"], row["unavailable_reason"]) == (None, "not_settled", "answers_missing")
    unknown = compare(a, b, {}, cb)
    assert unknown["nmb"] is None and unknown["unavailable_reason"] == "cost_unknown"


def test_a_failed_repetition_stops_a_decision_even_if_its_task_has_a_price():
    a, b, ca, cb = tasks()
    ca["t000"] = price(1, failed=1)
    row = compare(a, b, ca, cb)
    assert row["tasks"] == 80 and row["answers_missing"][0]["failed"] == 1
    assert row["interval"] is None and row["decision"] == "not_settled"


def test_currencies_must_be_known_and_agree_on_every_task():
    a, b, ca, cb = tasks()
    for currency in (frozenset(), frozenset({""}), frozenset({"USD", "EUR"}), frozenset({"EUR"})):
        cb["t000"] = TaskCost(2, currency, False)
        row = compare(a, b, ca, cb)
        assert row["unavailable_reason"] in {"cost_unknown", "different_currencies"}
        assert row["nmb"] is row["interval"] is None and row["decision"] == "not_settled"


def test_a_decimal_constant_cost_gap_does_not_create_spurious_certainty():
    a, b, _, _ = tasks()
    ca = {t: price(i / 10) for i, t in enumerate(a)}
    cb = {t: price(i / 10 + 0.2) for i, t in enumerate(a)}
    row = compare(a, b, ca, cb, value=0)
    assert row["nmb"] == -0.2 and row["interval"] is None
    assert row["unavailable_reason"] == "same_on_every_task"


@pytest.mark.parametrize(("value", "decision"), [(1, "not_worth_it"), (2, "not_settled"), (4, "worth_it")])
def test_a_decision_has_to_hold_for_every_way_of_marking_the_gaps(value, decision):
    a, b, ca, cb = tasks()
    a["t000"] = b["t000"] = b["t001"] = None
    row = compare(a, b, ca, cb, value=value)
    fills = [
        compare({**a, "t000": x}, {**b, "t000": y, "t001": z}, ca, cb, value=value)
        for x, y, z in product([0, 1], repeat=3)
    ]
    assert row["missing_outcomes"] == {"a": 1, "b": 2}
    assert row["nmb"] is None
    assert row["nmb_bounds"] == [min(r["nmb"] for r in fills), max(r["nmb"] for r in fills)]
    assert row["interval"] == [
        min(r["interval"][0] for r in fills), max(r["interval"][1] for r in fills),
    ]
    assert row["decision"] == decision
    if decision != "not_settled":
        assert all(r["decision"] == decision for r in fills)


def test_filling_against_b_cannot_by_itself_prove_b_is_not_worth_it():
    a, b, ca, cb = tasks()
    # If the four unmarked answers were wrong, B would lose. If right, it would not.
    for t in ("t000", "t002", "t004", "t006"):
        b[t] = None
    value = 1.55
    pessimistic = compare(a, {t: score or 0 for t, score in b.items()}, ca, cb, value=value)
    assert pessimistic["decision"] == "not_worth_it"
    row = compare(a, b, ca, cb, value=value)
    assert row["decision"] == "not_settled"


def test_many_gaps_give_bounds_only_unless_the_marks_are_irrelevant():
    a, b, ca, cb = tasks()
    a = dict.fromkeys(a)
    for i in range(5):
        cb[f"t{i:03d}"] = price(3)
    row = compare(a, b, ca, cb)
    assert row["nmb_bounds"] == [-1.5625, -0.5625]
    assert row["interval"] is None and row["decision"] == "not_settled"
    assert row["unavailable_reason"] == "too_many_missing_outcomes"
    assert compare(a, b, ca, cb, value=0)["decision"] == "not_worth_it"


def test_a_completion_with_no_range_prevents_a_decision():
    a, b, ca, cb = tasks()
    # With all zero marks the difference never varies.
    b = dict.fromkeys(b, 0)
    b["t003"] = None
    row = compare(a, b, ca, cb)
    assert row["interval"] is None and row["decision"] == "not_settled"


def test_what_a_quality_win_is_worth_with_saved_repetitions(tmp_path):
    manager = ExperimentManager(tmp_path / "runs")
    data = ex.write_tasks(tmp_path / "data.jsonl", 80)
    for group, rate, failures in [("grp_a", 1, 40), ("grp_b", 2, 20)]:
        provider = ex.Invented(group, ex.replies(80, range(failures)), real=False)
        ex.store_run(manager, data, group, provider, price=rate, metrics=("exact_match",), repetitions=3)
    left, right = ex.load(manager, ["grp_a", "grp_b"])
    outcomes, _ = outcomes_from_arms([left, right], "exact_match")
    verdict = decide(outcomes, gap=0.1, resamples=500)
    ca, cb = task_costs(left, manager), task_costs(right, manager)
    # B solves 20 more of 80 tasks. Each repetition costs 0.90 for A and 1.80 for B.
    rows = [
        compare(outcomes["grp_a"], outcomes["grp_b"], ca, cb, value, arm_a="grp_a", arm_b="grp_b")
        for value in (1, 10)
    ]
    assert [r["tasks"] for r in rows] == [80, 80]
    assert [(r["nmb"], r["decision"]) for r in rows] == [(-0.65, "not_worth_it"), (1.60, "worth_it")]
    assert verdict["outcome"] == "better" and verdict["recommended"] == "grp_b"


def test_large_finite_values_do_not_overflow_the_mean_or_the_bootstrap_variance():
    a, b, ca, _ = tasks()
    usual = compare(a, b, ca, ca, value=1)
    large = compare(a, b, ca, ca, value=1e307)
    assert large["nmb"] == pytest.approx(5e306)
    assert large["decision"] == "worth_it"
    assert [v / 1e307 for v in large["interval"]] == pytest.approx(usual["interval"])
    with pytest.raises(ValueError, match="value_per_solved"):
        compare(a, b, ca, ca, value=10**400)
    with pytest.raises(ValueError, match="too large"):
        compare(a, b, dict.fromkeys(a, price(1e308)), ca, value=1e308)
    # Even with every gain and the mean in range, the upper end can exceed the largest float.
    almost_all = {t: int(i >= 4) for i, t in enumerate(a)}
    with pytest.raises(ValueError, match="too large"):
        compare(a, almost_all, ca, ca, value=sys.float_info.max)


def test_an_endpoint_at_zero_is_not_a_decision():
    a, b, ca, _ = tasks()
    # At this seed the critical draws have 32 or 48 successes in 80, giving width 1/sqrt(96).
    for sign in (-1, 1):
        extra = 0.5 + sign / math.sqrt(96)
        row = compare(a, b, ca, dict.fromkeys(a, price(1 + extra)))
        assert 0 in row["interval"]
        assert row["decision"] == "not_settled"
