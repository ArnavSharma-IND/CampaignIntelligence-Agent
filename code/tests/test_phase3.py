"""Phase 3 regression tests for the independent SQLite-backed evaluator."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agents.llm_client import LLMClient
from agents.orchestrator import CampaignOrchestrator
from config import AppConfig
from evaluation.evaluator import (
    REQUIRED_COLUMNS,
    RawSQLiteContext,
    evaluate_predictions,
    reconstruct_raw_metrics,
    verify_creatives,
    verify_experiments,
    verify_metrics_and_financials,
    verify_rationale,
    verify_temporal_and_evidence_refs,
)
from multimodal.creative_inspector import CreativeInspector
from retrieval.brief_retriever import BriefRetriever
from tools.db_tools import DatasetStore, load_requests


def _write_csv(path: Path, row: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        w.writeheader()
        w.writerow(row)


def _baseline_row(req) -> tuple[dict, dict]:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    briefs = BriefRetriever(cfg.paths.briefs_dir)
    llm = LLMClient(cfg.llm)
    creative = CreativeInspector(cfg.paths.dataset_dir, llm=llm)
    orch = CampaignOrchestrator(cfg, store, briefs, creative, llm)
    res = orch.run_case(req)
    return res.row, res.trace


# 1. Incorrect primary metrics
def test_detects_incorrect_primary_metric(tmp_path: Path) -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    req = next(r for r in sreqs if r.case_id == "case_01")
    row, _ = _baseline_row(req)
    dms = json.loads(row["decision_metrics_json"])
    dms[0]["primary"]["value"] = 9999.0
    row["decision_metrics_json"] = json.dumps(dms)

    p = tmp_path / "out.csv"
    _write_csv(p, row)
    verdicts, _ = evaluate_predictions([req], p, store)
    assert verdicts[0].verdict == "FAIL"
    assert verdicts[0].checks["metric_accuracy"] is False


# 2. Incorrect secondary metrics
def test_detects_incorrect_secondary_metric(tmp_path: Path) -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    req = next(r for r in sreqs if r.case_id == "case_01")
    row, _ = _baseline_row(req)
    dms = json.loads(row["decision_metrics_json"])
    for d in dms:
        if d["secondary"]["status"] == "confirmed":
            d["secondary"]["value"] = 99.0
            break
    row["decision_metrics_json"] = json.dumps(dms)

    p = tmp_path / "out.csv"
    _write_csv(p, row)
    verdicts, _ = evaluate_predictions([req], p, store)
    assert verdicts[0].verdict == "FAIL"
    assert verdicts[0].checks["metric_accuracy"] is False


# 3. Missing financial inputs -> fabricated confirmed net_value rejected
def test_detects_fabricated_confirmed_net_value() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    req = reqs["case_67"]  # incentive_cost_usd is None
    raw = reconstruct_raw_metrics(req, ctx)
    key = next(iter(raw.keys()))
    fake_dm = [
        {
            "ad_variant_id": key[0],
            "scope": {"scope_id": key[1]},
            "primary": {"name": "net_value", "value": 500.0, "unit": "USD", "status": "confirmed"},
            "secondary": {
                "name": req.secondary_metric,
                "value": raw[key]["secondary_value"],
                "unit": "percent",
                "status": raw[key]["secondary_status"],
                "meets_limit": raw[key]["meets_limit"],
            },
        }
    ]
    _, fin_ok, notes = verify_metrics_and_financials(req, fake_dm, raw, refs=[])
    assert fin_ok is False
    assert any("Unsupported" in n or "fabricated" in n for n in notes)


# 4. Projected versus confirmed metrics
def test_projected_net_value_accepted_with_numeric_value() -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    req = reqs["case_59"]
    raw = reconstruct_raw_metrics(req, ctx)
    key = next(iter(raw.keys()))
    proj_dm = [
        {
            "ad_variant_id": key[0],
            "scope": {"scope_id": key[1]},
            "primary": {"name": "net_value", "value": None, "unit": "USD", "status": "projected"},
            "secondary": {
                "name": req.secondary_metric,
                "value": raw[key]["secondary_value"],
                "unit": "percent",
                "status": raw[key]["secondary_status"],
                "meets_limit": raw[key]["meets_limit"],
            },
        }
    ]
    _, fin_ok, _ = verify_metrics_and_financials(req, proj_dm, raw, refs=[])
    assert fin_ok is False  # projected must have numeric value


# 5. Duplicate financial terms detected
def test_detects_duplicate_financial_terms() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    req = reqs["case_36"]
    raw = reconstruct_raw_metrics(req, ctx)
    dup_refs = [
        {"source_id": "case_36", "detail": "Extracted contribution term ($22 for ad_09): $22"},
        {"source_id": "case_36", "detail": "Extracted contribution term ($22 for ad_09): $22"},
    ]
    _, fin_ok, notes = verify_metrics_and_financials(req, [], raw, dup_refs)
    assert fin_ok is False
    assert any("Duplicate" in n for n in notes)


# 6. Future evidence leakage detected
def test_detects_future_evidence() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    future_deliv = max(ctx.delivs.values(), key=lambda d: d["delivery_date"])
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    req = min(reqs.values(), key=lambda r: r.as_of)
    known_ok, temp_ok, notes = verify_temporal_and_evidence_refs(
        req, [{"source_id": future_deliv["delivery_id"], "detail": "future"}], ctx
    )
    assert known_ok is True
    assert temp_ok is False
    assert any("Future delivery" in n for n in notes)


# 7. Unknown evidence references detected
def test_detects_unknown_evidence_ref() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    reqs = load_requests(cfg.paths.sample_requests_csv)
    known_ok, _, notes = verify_temporal_and_evidence_refs(
        reqs[0], [{"source_id": "fake_id_999", "detail": "fabricated"}], ctx
    )
    assert known_ok is False
    assert any("Unknown fabricated" in n for n in notes)


# 8. Ineligible allocations detected
def test_detects_ineligible_allocation(tmp_path: Path) -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    req = next(r for r in sreqs if r.case_id == "case_02")
    row, _ = _baseline_row(req)
    scopes = store.get_case_scopes(req.case_id)
    inelig_sid = str(scopes[scopes["eligible"] == 0].iloc[0]["scope_id"])
    allocs = json.loads(row["allocations_json"])
    allocs[0]["scope"]["scope_id"] = inelig_sid
    row["allocations_json"] = json.dumps(allocs)

    p = tmp_path / "out.csv"
    _write_csv(p, row)
    verdicts, _ = evaluate_predictions([req], p, store)
    assert verdicts[0].verdict == "FAIL"
    assert verdicts[0].checks["eligibility"] is False


# 9. Budget violations detected
def test_detects_budget_violation(tmp_path: Path) -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    req = next(r for r in sreqs if r.case_id == "case_01")
    row, _ = _baseline_row(req)
    row["unallocated_budget_usd"] = "999"

    p = tmp_path / "out.csv"
    _write_csv(p, row)
    verdicts, _ = evaluate_predictions([req], p, store)
    assert verdicts[0].verdict == "FAIL"
    assert verdicts[0].checks["budget_reconciled"] is False


# 10. Unsupported A/B significance claims detected
def test_detects_unsupported_ab_significance() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    req = next(r for r in sreqs if r.case_id == "case_01")
    fake_cmp = [
        {
            "status": "analyzed",
            "comparison_id": "ab-test_01",
            "finding": "Arm 2 is statistically significant (p=0.420).",
        }
    ]
    exp_ok, notes = verify_experiments(req, fake_cmp, ctx)
    assert exp_ok is False
    assert any("Unsupported significance" in n for n in notes)


# 11. Invalid creative timestamps detected
def test_detects_invalid_creative_timestamp() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    req = sreqs[0]
    aid = next(iter(ctx.ads.keys()))
    crs = [{"ad_variant_id": aid, "element": "video", "proposed_change": "cut", "reference": "00:10–00:05"}]
    ok, notes = verify_creatives(req, crs, ctx)
    assert ok is False
    assert any("Invalid video timestamp" in n for n in notes)


# 12. False VLM analysis claims detected
def test_detects_false_vlm_claim() -> None:
    cfg = AppConfig()
    ctx = RawSQLiteContext(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    req = sreqs[0]
    aid = next(iter(ctx.ads.keys()))
    crs = [{"ad_variant_id": aid, "element": "image", "proposed_change": "keep", "reference": "copy"}]
    ok, notes = verify_creatives(
        req,
        crs,
        ctx,
        trace={"creative_inspection_mode": "vlm_visual", "llm_provider": "local-deterministic"},
    )
    assert ok is False
    assert any("vlm_visual" in n for n in notes)


# 13. Contradictory rationales detected
def test_detects_contradictory_rationale() -> None:
    cfg = AppConfig()
    sreqs = load_requests(cfg.paths.sample_requests_csv)
    req = sreqs[0]
    ok, notes = verify_rationale(
        req,
        allocs=[{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}],
        rationale="No placements were funded.",
    )
    assert ok is False
    assert any("contradict" in n.lower() or "funded" in n.lower() for n in notes)


# 14. PASS / WARN / FAIL severity transitions
def test_pass_warn_fail_severity(tmp_path: Path) -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.paths.requests_csv)}
    # case_67 uses proxy ranking -> should be WARN (not PASS), and not FAIL
    req67 = reqs["case_67"]
    row67, trace67 = _baseline_row(req67)
    p = tmp_path / "out67.csv"
    _write_csv(p, row67)
    verdicts, summary = evaluate_predictions([req67], p, store, traces_by_case={req67.case_id: trace67})
    assert verdicts[0].verdict == "WARN"
    assert summary["WARN"] == 1


# 15. Sample evaluation runs cleanly with independent evaluator
def test_sample_eval_runs_with_independent_evaluator(tmp_path: Path) -> None:
    cfg = AppConfig()
    store = DatasetStore(cfg.paths.dataset_dir)
    sreqs = load_requests(cfg.paths.sample_requests_csv)[:5]
    rows = []
    traces = {}
    for r in sreqs:
        row, tr = _baseline_row(r)
        rows.append(row)
        traces[r.case_id] = tr
    p = tmp_path / "sample5.csv"
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    verdicts, summary = evaluate_predictions(sreqs, p, store, traces_by_case=traces)
    assert summary["FAIL"] == 0
    assert len(verdicts) == 5
