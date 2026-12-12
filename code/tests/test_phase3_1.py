"""Phase 3.1 regression tests for financial evidence citations and independent financial validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agents.llm_client import LLMClient
from agents.orchestrator import CampaignOrchestrator
from agents.request_interpreter import extract_financial_terms, interpret_request
from analytics.metrics_engine import compute_case_metrics
from config import AppConfig
from evaluation.evaluator import (
    RawSQLiteContext,
    reconstruct_raw_metrics,
    verify_metrics_and_financials,
)
from multimodal.creative_inspector import CreativeInspector
from retrieval.brief_retriever import BriefRetriever
from tools.db_tools import DatasetStore, MarketingRequest, load_requests


def _run_case(cid: str):
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    briefs = BriefRetriever(cfg.paths.briefs_dir)
    llm = LLMClient(cfg.llm)
    creative = CreativeInspector(cfg.paths.dataset_dir, llm=llm)
    orch = CampaignOrchestrator(cfg, store, briefs, creative, llm)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    return reqs[cid], orch.run_case(reqs[cid]), store


# 1. Financial terms in request text with exact evidence citations (all 6 cases)
def test_request_text_financial_citations_preserved() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    for cid in ("case_36", "case_44", "case_158", "case_296", "case_532", "case_569"):
        req, res, _ = _run_case(cid)
        dms = json.loads(res.row["decision_metrics_json"])
        refs = json.loads(res.row["evidence_refs_json"])
        raw = reconstruct_raw_metrics(req, ctx)
        m_ok, f_ok, notes = verify_metrics_and_financials(req, dms, raw, refs, ctx=ctx)
        assert m_ok and f_ok, f"{cid} failed: {notes}"


# 2. Financial terms sourced from ad_limits (case_59, case_145)
def test_ad_limits_financial_citations_valid() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    for cid in ("case_59", "case_145"):
        req, res, _ = _run_case(cid)
        dms = json.loads(res.row["decision_metrics_json"])
        refs = json.loads(res.row["evidence_refs_json"])
        raw = reconstruct_raw_metrics(req, ctx)
        m_ok, f_ok, notes = verify_metrics_and_financials(req, dms, raw, refs, ctx=ctx)
        assert m_ok and f_ok, f"{cid} failed: {notes}"


# 3. Missing financial citations rejected
def test_missing_financial_citation_rejected() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    req, res, _ = _run_case("case_36")
    dms = json.loads(res.row["decision_metrics_json"])
    refs = [r for r in json.loads(res.row["evidence_refs_json"]) if "ad_09" not in r["detail"]]
    raw = reconstruct_raw_metrics(req, ctx)
    _, f_ok, notes = verify_metrics_and_financials(req, dms, raw, refs, ctx=ctx)
    assert f_ok is False
    assert any("Missing explicit financial citation" in n for n in notes)


# 4. Incorrect financial amounts rejected
def test_incorrect_financial_amount_rejected() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    req, res, _ = _run_case("case_36")
    dms = json.loads(res.row["decision_metrics_json"])
    dms[0]["primary"]["value"] = 1234.56
    refs = json.loads(res.row["evidence_refs_json"])
    raw = reconstruct_raw_metrics(req, ctx)
    _, f_ok, notes = verify_metrics_and_financials(req, dms, raw, refs, ctx=ctx)
    assert f_ok is False
    assert any("mismatch" in n for n in notes)


# 5. Incorrect ad associations rejected
def test_incorrect_ad_association_rejected() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    req, res, _ = _run_case("case_36")
    dms = json.loads(res.row["decision_metrics_json"])
    refs = json.loads(res.row["evidence_refs_json"])
    for r in refs:
        r["detail"] = r["detail"].replace("ad_09", "ad_999")
    raw = reconstruct_raw_metrics(req, ctx)
    _, f_ok, notes = verify_metrics_and_financials(req, dms, raw, refs, ctx=ctx)
    assert f_ok is False
    assert any("Missing explicit financial citation" in n for n in notes)


# 6. Future effective dates rejected
def test_future_effective_date_not_approved() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    req = MarketingRequest(
        case_id="case_36",
        campaign_id="campaign_02",
        question="The signed contribution terms published and effective on 2026-12-25 are $22 per qualifying unit for ad_09.",
        as_of="2026-12-16",
        decision_deadline="2026-12-20",
        budget_usd=125.0,
        objective="net_value",
        success_event="net_fulfilled_featured_apple_unit",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="late_gift_fulfillment_rate",
        secondary_operator="<=",
        secondary_limit_pct=6.0,
    )
    terms = extract_financial_terms(req, store)
    assert all(not t.approved for t in terms)
    sb = interpret_request(req, None, store)
    ms = compute_case_metrics(req, store, structured_brief=sb)
    assert all(m.primary["status"] == "unavailable" for m in ms)


# 7. Conflicting terms rejected
def test_conflicting_financial_terms_rejected() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    req = MarketingRequest(
        case_id="case_36",
        campaign_id="campaign_02",
        question="Signed contribution terms: $22 per qualifying unit for ad_09 and $30 for ad_09.",
        as_of="2026-12-16",
        decision_deadline="2026-12-20",
        budget_usd=125.0,
        objective="net_value",
        success_event="net_fulfilled_featured_apple_unit",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="late_gift_fulfillment_rate",
        secondary_operator="<=",
        secondary_limit_pct=6.0,
    )
    sb = interpret_request(req, None, store)
    ms = compute_case_metrics(req, store, structured_brief=sb)
    assert all(m.primary["status"] == "unavailable" for m in ms)

    raw = reconstruct_raw_metrics(req, ctx)
    fake_dm = [
        {
            "ad_variant_id": "ad_09",
            "scope": {"scope_id": "scope_1379"},
            "primary": {"name": "net_value", "value": 4819.36, "unit": "USD", "status": "confirmed"},
            "secondary": {
                "name": req.secondary_metric,
                "value": raw[("ad_09", "scope_1379")]["secondary_value"],
                "unit": "percent",
                "status": "confirmed",
                "meets_limit": True,
            },
        }
    ]
    _, f_ok, notes = verify_metrics_and_financials(req, fake_dm, raw, refs=[], ctx=ctx)
    assert f_ok is False
    assert any("Conflicting" in n for n in notes)


# 8. Duplicate terms rejected
def test_duplicate_financial_citations_rejected() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    req, res, _ = _run_case("case_36")
    dms = json.loads(res.row["decision_metrics_json"])
    refs = json.loads(res.row["evidence_refs_json"])
    fin_ref = next(r for r in refs if "ad_09" in r["detail"] and "22" in r["detail"])
    refs.append(dict(fin_ref))
    raw = reconstruct_raw_metrics(req, ctx)
    _, f_ok, notes = verify_metrics_and_financials(req, dms, raw, refs, ctx=ctx)
    assert f_ok is False
    assert any("Duplicate" in n for n in notes)


# 9. Revenue-only terms rejected
def test_revenue_only_rejected_as_contribution() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    req = MarketingRequest(
        case_id="case_36",
        campaign_id="campaign_02",
        question="Gross sales revenue is $50 per unit for ad_09.",
        as_of="2026-12-16",
        decision_deadline="2026-12-20",
        budget_usd=125.0,
        objective="net_value",
        success_event="net_fulfilled_featured_apple_unit",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="late_gift_fulfillment_rate",
        secondary_operator="<=",
        secondary_limit_pct=6.0,
    )
    raw = reconstruct_raw_metrics(req, ctx)
    fake_dm = [
        {
            "ad_variant_id": "ad_09",
            "scope": {"scope_id": "scope_1379"},
            "primary": {"name": "net_value", "value": 1000.0, "unit": "USD", "status": "confirmed"},
            "secondary": {
                "name": req.secondary_metric,
                "value": raw[("ad_09", "scope_1379")]["secondary_value"],
                "unit": "percent",
                "status": "confirmed",
                "meets_limit": True,
            },
        }
    ]
    _, f_ok, _ = verify_metrics_and_financials(req, fake_dm, raw, refs=[], ctx=ctx)
    assert f_ok is False


# 10. Projected versus confirmed values enforced
def test_projected_labeled_as_confirmed_rejected() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    req, res, _ = _run_case("case_59")
    dms = json.loads(res.row["decision_metrics_json"])
    for d in dms:
        if d["primary"]["status"] == "projected":
            d["primary"]["status"] = "confirmed"
    refs = json.loads(res.row["evidence_refs_json"])
    raw = reconstruct_raw_metrics(req, ctx)
    _, f_ok, notes = verify_metrics_and_financials(req, dms, raw, refs, ctx=ctx)
    assert f_ok is False
    assert any("status mismatch" in n for n in notes)


# 11. Flexible citation wording accepted by independent evaluator
def test_flexible_citation_wording_accepted() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    req, res, _ = _run_case("case_36")
    dms = json.loads(res.row["decision_metrics_json"])
    raw = reconstruct_raw_metrics(req, ctx)
    custom_refs = [
        {"source_id": "case_36", "detail": "Request states ad_09 yields $22.00 per unit."},
        {"source_id": "case_36", "detail": "Request states ad_11 yields $25.00 per unit."},
    ]
    m_ok, f_ok, notes = verify_metrics_and_financials(req, dms, raw, custom_refs, ctx=ctx)
    assert m_ok and f_ok, f"Unexpected failure on valid custom wording: {notes}"
