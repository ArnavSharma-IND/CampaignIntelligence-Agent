"""Comprehensive test suite for Orchestrate December 2026 agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agents.llm_client import LLMClient
from agents.orchestrator import CampaignOrchestrator
from analytics.experiment_analyzer import analyze_ab_tests
from analytics.metrics_engine import compute_case_metrics
from config import AppConfig
from evaluation.evaluator import evaluate_predictions
from multimodal.creative_inspector import CreativeInspector
from optimization.budget_optimizer import optimize_budget
from retrieval.brief_retriever import BriefRetriever
from tools.db_tools import DatasetStore, load_requests


def test_data_integrity() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    briefs = BriefRetriever(cfg.paths.briefs_dir)
    reqs = load_requests(cfg.paths.requests_csv)
    sreqs = load_requests(cfg.paths.sample_requests_csv)

    assert len(briefs.briefs) == 30
    assert len(reqs) == 500
    assert len(sreqs) == 37
    assert len(store.ads) == 221
    assert len(store.case_scopes) == 1239


def test_cutoff_and_metric_reconstruction() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    case01 = next(r for r in sreqs if r.case_id == "case_01")
    metrics = compute_case_metrics(case01, store)
    assert len(metrics) > 0
    for m in metrics:
        assert m.primary["status"] in {"confirmed", "pending", "unavailable"}
        assert m.secondary["status"] in {"confirmed", "pending", "unavailable"}


def test_ab_analysis_and_creative_timestamps() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    creative = CreativeInspector(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    case01 = next(r for r in sreqs if r.case_id == "case_01")
    metrics = compute_case_metrics(case01, store)
    exp = analyze_ab_tests(case01, store, metrics)
    assert len(exp.comparisons) >= 1
    assert exp.comparisons[0]["comparison_id"] == "ab-test_01"
    cr = creative.analyze_case_creatives(case01, store, metrics)
    assert len(cr.recommendations) >= 1
    assert "00:03" in cr.recommendations[0]["reference"]


def test_budget_optimization_reconciles() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    for req in sreqs[:10]:
        metrics = compute_case_metrics(req, store)
        opt = optimize_budget(req, metrics)
        alloc_sum = sum(float(a["allocation_usd"]) for a in opt.allocations)
        assert abs((alloc_sum + float(opt.unallocated_budget_usd)) - req.budget_usd) <= 0.02
        for a in opt.allocations:
            ad = store.get_ad(a["ad_variant_id"])
            assert ad is not None and ad["ad_source"] == "campaign"


def test_end_to_end_sample_pass() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    briefs = BriefRetriever(cfg.paths.briefs_dir)
    creative = CreativeInspector(cfg.paths.dataset_dir)
    llm = LLMClient(cfg.llm)
    orch = CampaignOrchestrator(cfg, store, briefs, creative, llm)
    sreqs = load_requests(cfg.paths.sample_requests_csv)[:5]
    for req in sreqs:
        res = orch.run_case(req)
        for col in [
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ]:
            parsed = json.loads(res.row[col])
            assert isinstance(parsed, list)
        assert res.row["rationale"].strip()
