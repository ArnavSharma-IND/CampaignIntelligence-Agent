"""Phase 2 regression tests for structured interpretation, multimodal, experiment uncertainty, LLM/VLM resilience, and proxy safeguards."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agents.llm_client import LLMClient
from agents.orchestrator import CampaignOrchestrator
from agents.request_interpreter import extract_financial_terms, interpret_request
from analytics.experiment_analyzer import analyze_ab_tests, maybe_propose_test, two_proportion_p_value
from analytics.metrics_engine import AdScopeMetrics, _build_primary_metric, compute_case_metrics
from config import AppConfig, LLMConfig
from multimodal.creative_inspector import CreativeInspector
from optimization.budget_optimizer import optimize_budget
from retrieval.brief_retriever import BriefRetriever
from tools.db_tools import DatasetStore, MarketingRequest, load_requests


class _SampleSchema(BaseModel):
    answer: str
    score: int


def _make_req(**kwargs) -> MarketingRequest:
    defaults = dict(
        case_id="case_p2",
        campaign_id="campaign_01",
        question="Allocate budget.",
        as_of="2026-12-16",
        decision_deadline="2026-12-20",
        budget_usd=125.0,
        objective="net_value",
        success_event="qualifying_order",
        outcome_value_usd=None,
        incentive_cost_usd=None,
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=8.0,
    )
    defaults.update(kwargs)
    return MarketingRequest(**defaults)


# 1. Financial term extraction from free text (case_36, case_44)
def test_financial_term_extraction_free_text() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}

    case36 = reqs["case_36"]
    terms36 = extract_financial_terms(case36, store)
    by_ad = {t.ad_id: t for t in terms36 if t.term_type == "contribution"}
    assert by_ad["ad_09"].value_usd == 22.0
    assert by_ad["ad_11"].value_usd == 25.0
    assert by_ad["ad_09"].approved is True
    assert by_ad["ad_09"].already_includes_incentives is True


# 2. Ambiguous / unapproved financial terms (next-cycle revision ignored in case_59)
def test_unapproved_financial_terms_ignored() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    terms59 = extract_financial_terms(reqs["case_59"], store)
    ad101_terms = [t for t in terms59 if t.ad_id == "ad_101"]
    assert len(ad101_terms) == 1
    assert ad101_terms[0].value_usd == 9.20  # 11.45 next-cycle revision must be excluded


# 3. Revenue versus contribution distinction
def test_revenue_not_treated_as_contribution() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    req = _make_req(question="Average revenue is $50 per order. Allocate budget.")
    brief = interpret_request(req, None, store)
    assert any(t.term_type == "revenue" and not t.approved for t in brief.extracted_financial_terms)
    prim = _build_primary_metric(req, spend=100.0, outcomes=10, outcome_status="confirmed", ad_id="ad_1", structured_brief=brief)
    assert prim["status"] == "unavailable"
    assert prim["value"] is None


# 4. Reservation-price projections (case_59 & case_145)
def test_reservation_price_projection() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    for cid in ("case_59", "case_145"):
        r = reqs[cid]
        sb = interpret_request(r, None, store)
        assert sb.is_reservation_projection is True
        metrics = compute_case_metrics(r, store, structured_brief=sb)
        assert any(m.primary["status"] == "projected" for m in metrics)


# 5. Structured brief extraction
def test_structured_brief_extraction() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    briefs = BriefRetriever(cfg.paths.briefs_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    r = reqs["case_59"]
    sb = interpret_request(r, briefs.get(r.campaign_id), store)
    assert sb.case_id == "case_59"
    assert "Los Angeles" in sb.eligible_markets
    assert "Ho Chi Minh City" not in sb.eligible_markets


# 6. Unsupported visual claims prevented when VLM unavailable
def test_no_unsupported_visual_claims_without_vlm() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    inspector = CreativeInspector(cfg.paths.dataset_dir, llm=None)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    r = reqs["case_55"]
    metrics = compute_case_metrics(r, store)
    insight = inspector.analyze_case_creatives(r, store, metrics)
    assert insight.inspection_mode == "metadata_and_copy_only"
    assert len(insight.recommendations) >= 1
    assert "no VLM visual inspection" in insight.recommendations[0]["proposed_change"]


# 7. Image interpretation fallback & non-empty reference
def test_image_metadata_and_nonempty_reference() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    inspector = CreativeInspector(cfg.paths.dataset_dir, llm=None)
    img_ads = store.ads[store.ads["media_path"].fillna("").str.endswith(".jpg")]
    sample_path = str(img_ads.iloc[0]["media_path"])
    info = inspector.inspect_media(sample_path)
    assert info["exists"] is True
    assert info["media_kind"] == "image"
    assert info["width"] > 0 and info["height"] > 0


# 8. Video timestamp accuracy
def test_video_timestamp_accuracy() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    inspector = CreativeInspector(cfg.paths.dataset_dir, llm=None)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    case01 = next(r for r in sreqs if r.case_id == "case_01")
    metrics = compute_case_metrics(case01, store)
    insight = inspector.analyze_case_creatives(case01, store, metrics)
    assert any(rec["reference"] == "00:03–00:04" for rec in insight.recommendations)


# 9. A/B statistical uncertainty
def test_ab_statistical_uncertainty() -> None:
    p_small = two_proportion_p_value(2, 1000, 3, 1000)
    assert p_small is not None and p_small > 0.05
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    case58 = reqs["case_58"]
    metrics = compute_case_metrics(case58, store)
    exp = analyze_ab_tests(case58, store, metrics)
    assert len(exp.comparisons) >= 1
    assert "Uncertainty" in exp.comparisons[0]["finding"] or "Rate test" in exp.comparisons[0]["finding"]


# 10. Missing experiment costs
def test_missing_experiment_costs_reported() -> None:
    req = _make_req(objective="cost_per_outcome", question="Propose a follow-up A/B test.")
    prop = maybe_propose_test(req, unallocated_budget_usd=50.0, has_pending_or_missing=False)
    assert prop is not None
    assert "estimated_cost_usd" not in prop
    assert "explicit per-arm or total test cost" in prop.get("missing_information", [])


# 11. Invalid LLM JSON rejected cleanly
def test_invalid_llm_json_rejected() -> None:
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json"))],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )
            )
        )
    )
    llm = LLMClient(LLMConfig(use_llm=True, provider="openai", model="gpt-4o-mini"), client_override=fake_client)
    parsed = llm.generate_json("sys", "usr", _SampleSchema)
    assert parsed is None


# 12. Provider failure handled gracefully
def test_provider_failure_fallback() -> None:
    def _boom(**kw):
        raise RuntimeError("API down")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_boom)))
    llm = LLMClient(
        LLMConfig(use_llm=True, provider="openai", model="gpt-4o-mini", max_retries=0, retry_backoff_sec=0.0),
        client_override=fake_client,
    )
    assert llm.generate_text("sys", "usr") is None
    assert llm.usage.by_model[("openai", "gpt-4o-mini")].failed_calls == 1


# 13. Retry behaviour succeeds after transient failure
def test_retry_succeeds_after_transient_error() -> None:
    state = {"n": 0}

    def _flaky(**kw):
        state["n"] += 1
        if state["n"] == 1:
            raise TimeoutError("transient timeout")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer":"ok","score":1}'))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
        )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_flaky)))
    llm = LLMClient(
        LLMConfig(use_llm=True, provider="openai", model="gpt-4o-mini", max_retries=1, retry_backoff_sec=0.0),
        client_override=fake_client,
    )
    res = llm.generate_json("sys", "usr", _SampleSchema)
    assert res is not None and res.answer == "ok" and res.score == 1
    assert state["n"] == 2


# 14. Token and cost reporting
def test_token_and_cost_reporting() -> None:
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="rationale"))],
                    usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500),
                )
            )
        )
    )
    llm = LLMClient(LLMConfig(use_llm=True, provider="openai", model="gpt-4o-mini"), client_override=fake_client)
    out = llm.generate_text("sys", "usr")
    assert out == "rationale"
    st = llm.usage.by_model[("openai", "gpt-4o-mini")]
    assert st.calls == 1 and st.input_tokens == 1000 and st.output_tokens == 500
    assert abs(st.estimated_cost_usd - 0.00045) < 1e-9


# 15. Proxy ranking disclosure
def test_proxy_ranking_disclosure() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    briefs = BriefRetriever(cfg.paths.briefs_dir)
    llm = LLMClient(cfg.llm)
    creative = CreativeInspector(cfg.paths.dataset_dir, llm=llm)
    orch = CampaignOrchestrator(cfg, store, briefs, creative, llm)

    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    # case_67 has outcome_value_usd=42.0, incentive_cost_usd=None -> unavailable net_value -> proxy ranking
    res = orch.run_case(reqs["case_67"])
    assert res.trace["optimization_mode"] == "proxy_outcomes_per_dollar"
    assert "proxy ranking" in res.row["rationale"].lower()
    assert "not financial roi" in res.row["rationale"].lower()
