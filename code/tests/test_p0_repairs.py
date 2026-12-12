"""Regression tests for Phase 1 P0 correctness repairs."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from analytics.experiment_analyzer import extract_proposed_test_cost, maybe_propose_test
from analytics.metrics_engine import AdScopeMetrics, _build_primary_metric, compute_case_metrics
from config import AppConfig
from optimization.budget_optimizer import optimize_budget
from tools.db_tools import DatasetStore, MarketingRequest, load_requests


def _make_req(
    objective: str = "net_value",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    question: str = "Allocate budget.",
    budget_usd: float = 125.0,
) -> MarketingRequest:
    return MarketingRequest(
        case_id="case_test",
        campaign_id="campaign_01",
        question=question,
        as_of="2026-12-16",
        decision_deadline="2026-12-20",
        budget_usd=budget_usd,
        objective=objective,
        success_event="qualifying_order",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=8.0,
    )


def _make_candidate(
    ad_id: str,
    scope_id: str,
    primary: dict,
    spend_usd: float = 100.0,
    outcomes: int = 20,
    meets_limit: bool = True,
    eligible: bool = True,
) -> AdScopeMetrics:
    return AdScopeMetrics(
        ad_id=ad_id,
        ad_source="campaign",
        scope_id=scope_id,
        eligible=eligible,
        scope_max_spend_usd=150.0,
        ad_max_spend_usd=None,
        remaining_capacity=None,
        limit_reason="",
        delivery_ids=["delivery_1"],
        spend_usd=spend_usd,
        impressions=1000,
        clicks=50,
        interactions=60,
        video_starts=0,
        qualifying_outcomes=outcomes,
        primary=primary,
        secondary={
            "name": "return_rate",
            "value": 3.5 if meets_limit else 12.0,
            "unit": "percent",
            "status": "confirmed",
            "operator": "<=",
            "limit": 8.0,
            "meets_limit": meets_limit,
        },
        sec_numerator=1,
        sec_denominator=28,
    )


# 1. Missing outcome value
def test_missing_outcome_value() -> None:
    req = _make_req(outcome_value_usd=None, incentive_cost_usd=2.0)
    prim = _build_primary_metric(req, spend=100.0, outcomes=20, outcome_status="confirmed")
    assert prim["status"] == "unavailable"
    assert prim["value"] is None

    cand = _make_candidate("ad_1", "scope_1", prim, spend_usd=100.0, outcomes=20)
    opt = optimize_budget(req, [cand])
    assert len(opt.allocations) == 1
    assert opt.allocations[0]["ad_variant_id"] == "ad_1"


# 2. Explicit zero outcome value
def test_explicit_zero_outcome_value() -> None:
    req = _make_req(outcome_value_usd=0.0, incentive_cost_usd=0.0)
    prim = _build_primary_metric(req, spend=100.0, outcomes=20, outcome_status="confirmed")
    assert prim["status"] == "confirmed"
    assert prim["value"] == -100

    cand = _make_candidate("ad_1", "scope_1", prim, spend_usd=100.0, outcomes=20)
    opt = optimize_budget(req, [cand])
    assert opt.allocations == []
    assert opt.unallocated_budget_usd == 125.0


# 3. Missing incentive cost
def test_missing_incentive_cost() -> None:
    req = _make_req(outcome_value_usd=42.0, incentive_cost_usd=None)
    prim = _build_primary_metric(req, spend=100.0, outcomes=20, outcome_status="confirmed")
    assert prim["status"] == "unavailable"
    assert prim["value"] is None

    cand = _make_candidate("ad_1", "scope_1", prim, spend_usd=100.0, outcomes=20)
    opt = optimize_budget(req, [cand])
    assert len(opt.allocations) == 1


# 4. Both financial values unavailable (including real case_36 & case_44)
def test_both_financial_values_unavailable_and_real_cases() -> None:
    req = _make_req(outcome_value_usd=None, incentive_cost_usd=None)
    prim = _build_primary_metric(req, spend=100.0, outcomes=20, outcome_status="confirmed")
    assert prim["status"] == "unavailable"
    assert prim["value"] is None

    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    for cid in ("case_36", "case_44"):
        r = reqs[cid]
        metrics = compute_case_metrics(r, store)
        assert all(m.primary["status"] == "unavailable" for m in metrics)
        opt = optimize_budget(r, metrics)
        assert len(opt.allocations) >= 1
        assert opt.unallocated_budget_usd == 0


# 5. Negative legitimate net value
def test_negative_legitimate_net_value() -> None:
    req = _make_req(outcome_value_usd=5.0, incentive_cost_usd=2.0)
    prim = _build_primary_metric(req, spend=100.0, outcomes=10, outcome_status="confirmed")
    assert prim["status"] == "confirmed"
    assert prim["value"] == -70

    cand = _make_candidate("ad_1", "scope_1", prim, spend_usd=100.0, outcomes=10)
    opt = optimize_budget(req, [cand])
    assert opt.allocations == []


# 6. Positive legitimate net value
def test_positive_legitimate_net_value() -> None:
    req = _make_req(outcome_value_usd=30.0, incentive_cost_usd=5.0)
    prim = _build_primary_metric(req, spend=100.0, outcomes=10, outcome_status="confirmed")
    assert prim["status"] == "confirmed"
    assert prim["value"] == 150

    cand = _make_candidate("ad_1", "scope_1", prim, spend_usd=100.0, outcomes=10)
    opt = optimize_budget(req, [cand])
    assert len(opt.allocations) == 1
    assert opt.allocations[0]["allocation_usd"] == 125


# 7. Campaign budget mistakenly appearing before test cost
def test_budget_before_test_cost_not_conflated() -> None:
    q = (
        "The client has $145 left. Propose a comparison. "
        "A useful comparison requires at least $24 of media per arm plus a one-time $12 setup fee."
    )
    cost = extract_proposed_test_cost(q)
    assert cost == 60.0

    req = _make_req(objective="cost_per_outcome", question=q, budget_usd=145.0)
    prop = maybe_propose_test(req, unallocated_budget_usd=65.0, has_pending_or_missing=False)
    assert prop is not None
    assert prop["estimated_cost_usd"] == 60.0
    assert prop["fits_budget"] is True


# 8. Explicit per-arm test cost
def test_explicit_per_arm_test_cost() -> None:
    q = "Recommend a test. A useful comparison requires at least $27 of media per arm."
    cost = extract_proposed_test_cost(q)
    assert cost == 54.0


# 9. Unknown test cost (including real case_143)
def test_unknown_test_cost() -> None:
    cfg = AppConfig()
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    case143 = reqs["case_143"]
    assert extract_proposed_test_cost(case143.question) is None
    prop = maybe_propose_test(case143, unallocated_budget_usd=0.0, has_pending_or_missing=False)
    assert prop is not None
    assert "estimated_cost_usd" not in prop
    assert "fits_budget" not in prop


# 10. Test cost genuinely exceeding available budget
def test_test_cost_exceeds_available_budget() -> None:
    q = "Design a test. A useful comparison requires at least $24 of media per arm plus a one-time $12 setup fee."
    req = _make_req(objective="cost_per_outcome", question=q, budget_usd=100.0)
    prop = maybe_propose_test(req, unallocated_budget_usd=40.0, has_pending_or_missing=False)
    assert prop is not None
    assert prop["estimated_cost_usd"] == 60.0
    assert prop["available_for_test_usd"] == 40.0
    assert prop["fits_budget"] is False
