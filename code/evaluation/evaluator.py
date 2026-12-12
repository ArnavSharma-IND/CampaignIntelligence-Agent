"""Independent SQLite-backed evaluator for Orchestrate December 2026.

This evaluator queries the original SQLite databases directly rather than
reusing the agent's internal analytics or optimizer modules.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from agents.llm_client import UsageTracker
from tools.db_tools import DatasetStore, MarketingRequest


EVALUATOR_VERSION = "3.1.0"

REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
_TS_RANGE_RE = re.compile(r"(\d{2}):(\d{2})\s*[–-]\s*(\d{2}):(\d{2})")


@dataclass
class CaseVerdict:
    case_id: str
    verdict: str  # PASS | WARN | FAIL
    reason: str
    checks: dict[str, bool]
    warnings: list[str] = field(default_factory=list)


def _parse_json_array(val: str) -> tuple[bool, list[Any]]:
    try:
        parsed = json.loads(val)
        return isinstance(parsed, list), parsed if isinstance(parsed, list) else []
    except Exception:
        return False, []


def _is_settled(settles_on: Any, as_of: str) -> bool:
    if settles_on is None:
        return True
    s = str(settles_on).strip()
    if not s or s.lower() in ("none", "nan"):
        return True
    return s <= as_of


def _check_sec_limit(value: float, op: str, limit: float) -> bool:
    if op == "<=":
        return value <= limit + 1e-9
    if op == ">=":
        return value >= limit - 1e-9
    return False


def _two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float | None:
    if n1 <= 0 or n2 <= 0:
        return None
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    if se <= 1e-12:
        return 1.0
    z = abs((k1 / n1) - (k2 / n2)) / se
    return math.erfc(z / math.sqrt(2.0))


class RawSQLiteContext:
    """Direct read-only SQLite accessor independent of the agent's DatasetStore."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.ads = self._load("ads.sqlite", "ads", "ad_id")
        self.scopes = self._load("case_scopes.sqlite", "case_scopes", "scope_id")
        self.delivs = self._load("delivery_report.sqlite", "delivery_report", "delivery_id")
        self.outcomes = self._load("outcome_reports.sqlite", "outcome_reports", "report_id")
        self.secondaries = self._load("secondary_reports.sqlite", "secondary_reports", "report_id")
        self.limits = self._load("ad_limits.sqlite", "ad_limits", "limit_id")
        self.vid_segs = self._load("video_segment_metrics.sqlite", "video_segment_metrics", "segment_report_id")
        self.ab_rows = self._load_all("ab_tests.sqlite", "ab_tests")
        self.ab_ids = {r["comparison_id"] for r in self.ab_rows}
        self.campaign_ids = {f"campaign_{i:02d}" for i in range(1, 31)}

    def _load_all(self, db_name: str, table: str) -> list[dict[str, Any]]:
        conn = sqlite3.connect(self.dataset_dir / db_name)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(f"SELECT * FROM {table}").fetchall()]
        finally:
            conn.close()

    def _load(self, db_name: str, table: str, pk: str) -> dict[str, dict[str, Any]]:
        return {str(r[pk]): r for r in self._load_all(db_name, table)}


def reconstruct_raw_metrics(
    req: MarketingRequest,
    ctx: RawSQLiteContext,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Independently reconstruct ground-truth metrics from raw SQLite tables."""
    case_scopes = {
        sid: s for sid, s in ctx.scopes.items() if s["case_id"] == req.case_id
    }
    raw: dict[tuple[str, str], dict[str, Any]] = {}

    for sid, srow in case_scopes.items():
        delivs = [
            d
            for d in ctx.delivs.values()
            if d["scope_id"] == sid and d["delivery_date"] <= req.as_of
        ]
        by_ad: dict[str, list[dict[str, Any]]] = {}
        for d in delivs:
            by_ad.setdefault(str(d["ad_id"]), []).append(d)

        for aid, dlist in by_ad.items():
            dids = {str(d["delivery_id"]) for d in dlist}
            spend = sum(float(d["spend_usd"] or 0.0) for d in dlist)

            # Outcomes
            outs = [
                o
                for o in ctx.outcomes.values()
                if o["delivery_id"] in dids
                and o["reported_on"] <= req.as_of
                and o["event"] == req.success_event
            ]
            stage_outs = [o for o in outs if o["stage"] == "outcome"] or outs
            out_val: int | None = None
            out_status = "unavailable"
            if stage_outs:
                if any((not _is_settled(o["settles_on"], req.as_of)) or o["count"] is None for o in stage_outs):
                    out_status = "pending"
                else:
                    out_val = sum(int(o["count"]) for o in stage_outs)
                    out_status = "confirmed"

            # Secondary
            secs = [
                s
                for s in ctx.secondaries.values()
                if s["delivery_id"] in dids
                and s["reported_on"] <= req.as_of
                and s["metric"] == req.secondary_metric
            ]
            sec_val: float | None = None
            sec_status = "unavailable"
            meets_limit: bool | None = None
            if secs:
                if any(
                    (not _is_settled(s["settles_on"], req.as_of))
                    or s["numerator"] is None
                    or s["denominator"] is None
                    for s in secs
                ):
                    sec_status = "pending"
                else:
                    num = sum(int(s["numerator"]) for s in secs)
                    den = sum(int(s["denominator"]) for s in secs)
                    if den > 0:
                        sec_val = round((num / den) * 100.0, 2)
                        sec_status = "confirmed"
                        meets_limit = _check_sec_limit(sec_val, req.secondary_operator, req.secondary_limit_pct)

            # Primary ground truth
            prim_val: float | None = None
            prim_status = out_status
            if out_status == "confirmed" and out_val is not None:
                if req.objective == "cost_per_outcome":
                    if out_val > 0:
                        prim_val = round(spend / out_val, 2)
                    else:
                        prim_status = "unavailable"
                elif req.objective == "max_confirmed_outcomes":
                    prim_val = float(out_val)
                elif req.objective == "net_value":
                    if req.outcome_value_usd is not None and req.incentive_cost_usd is not None:
                        prim_val = round(
                            out_val * (float(req.outcome_value_usd) - float(req.incentive_cost_usd)) - spend,
                            2,
                        )
                    else:
                        # May be projected/confirmed via signed terms in brief/limits
                        prim_status = "requires_extracted_terms"

            # Ad limits
            ad_lims = sorted(
                [
                    l
                    for l in ctx.limits.values()
                    if l["scope_id"] == sid
                    and l["ad_id"] == aid
                    and l["reported_on"] <= req.as_of
                    and l["effective_on"] <= req.as_of
                ],
                key=lambda x: x["effective_on"],
            )
            ad_cap = float(ad_lims[-1]["max_spend_usd"]) if ad_lims and ad_lims[-1]["max_spend_usd"] is not None else None
            rem_cap = int(ad_lims[-1]["remaining_capacity"]) if ad_lims and ad_lims[-1]["remaining_capacity"] is not None else None

            ad_info = ctx.ads.get(aid, {})
            raw[(aid, sid)] = {
                "eligible": int(srow["eligible"]) == 1,
                "ad_source": ad_info.get("ad_source"),
                "scope_max_spend_usd": float(srow["max_spend_usd"]) if srow["max_spend_usd"] is not None else None,
                "ad_max_spend_usd": ad_cap,
                "remaining_capacity": rem_cap,
                "spend_usd": round(spend, 2),
                "outcomes": out_val,
                "primary_status": prim_status,
                "primary_value": prim_val,
                "secondary_status": sec_status,
                "secondary_value": sec_val,
                "meets_limit": meets_limit,
                "delivery_ids": dids,
            }
    return raw


_EFF_DATE_RE = re.compile(r"effective\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_AD_CONTRIB_RE = re.compile(
    r"\$\s*(\d+(?:\.\d+)?)\s*(?:per\s+qualifying\s+(?:unit|order)\s+)?(?:for\s+)?(ad_\d+)"
    r"|(ad_\d+)[^.$]{0,30}\$\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_LIM_CONTRIB_RE = re.compile(
    r"contribution\s+(?:is\s+)?\$\s*(\d+(?:\.\d+)?)\s*per\s+qualifying\s+(?:order|unit)",
    re.IGNORECASE,
)
_REV_ONLY_RE = re.compile(
    r"\b(revenue|gross\s+sales|order\s+value)\s+(?:is|of)\s+\$\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RES_PROJ_RE = re.compile(
    r"reservations?\s+are\s+full-budget\s+alternatives|project\s+whole\s+qualifying\s+outcomes",
    re.IGNORECASE,
)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _independently_extract_financial_terms(
    req: MarketingRequest,
    ctx: RawSQLiteContext | None,
) -> tuple[list[dict[str, Any]], bool]:
    """Independently extract financial terms from req.question and raw ad_limits."""
    terms: list[dict[str, Any]] = []
    q = req.question
    is_res_proj = bool(_RES_PROJ_RE.search(q))

    for m in _REV_ONLY_RE.finditer(q):
        terms.append(
            {
                "ad_id": None,
                "value_usd": float(m.group(2)),
                "term_type": "revenue",
                "approved": False,
                "source_id": req.case_id,
            }
        )

    if "signed contribution" in q.lower():
        eff_m = _EFF_DATE_RE.search(q)
        eff_date = eff_m.group(1) if eff_m else None
        is_eff = (eff_date is None) or (eff_date <= req.as_of)
        inc_incl = "already reflect returns and offer credits" in q.lower()
        for m in _AD_CONTRIB_RE.finditer(q):
            val = float(m.group(1) or m.group(4))
            aid = str(m.group(2) or m.group(3))
            terms.append(
                {
                    "ad_id": aid,
                    "value_usd": val,
                    "term_type": "contribution",
                    "effective_on": eff_date,
                    "approved": is_eff,
                    "already_includes_incentives": inc_incl,
                    "source_id": req.case_id,
                }
            )

    if ctx is not None:
        case_scope_ids = {sid for sid, s in ctx.scopes.items() if s["case_id"] == req.case_id}
        for lrow in ctx.limits.values():
            if lrow["scope_id"] not in case_scope_ids:
                continue
            if lrow["reported_on"] > req.as_of or lrow["effective_on"] > req.as_of:
                continue
            reason = str(lrow.get("reason") or "")
            r_low = reason.lower()
            if not reason or "not approved" in r_low or "next-cycle" in r_low:
                continue
            if "signed account finance terms" in r_low:
                cm = _LIM_CONTRIB_RE.search(reason)
                if cm:
                    terms.append(
                        {
                            "ad_id": str(lrow["ad_id"]),
                            "value_usd": float(cm.group(1)),
                            "term_type": "contribution",
                            "effective_on": str(lrow["effective_on"]),
                            "approved": True,
                            "already_includes_incentives": ("before the per-order incentive" not in r_low),
                            "source_id": str(lrow["limit_id"]),
                        }
                    )
    return terms, is_res_proj


def _has_explicit_financial_citation(
    refs: list[Any],
    ad_id: str,
    source_id: str,
    amount_usd: float,
) -> bool:
    """Recognize any legitimate citation referencing source_id, ad_id, and amount_usd."""
    amt_forms = {
        f"{amount_usd:g}",
        f"{amount_usd:.2f}",
        f"{amount_usd:.1f}",
    }
    for r in refs:
        if not isinstance(r, dict):
            continue
        if str(r.get("source_id", "")).strip() != source_id:
            continue
        det = str(r.get("detail", ""))
        if ad_id in det and any(af in det for af in amt_forms):
            return True
    return False


def verify_metrics_and_financials(
    req: MarketingRequest,
    dms: list[Any],
    raw: dict[tuple[str, str], dict[str, Any]],
    refs: list[Any],
    ctx: RawSQLiteContext | None = None,
) -> tuple[bool, bool, list[str]]:
    """Verify metric accuracy and financial integrity independently."""
    metric_ok = True
    financial_ok = True
    notes: list[str] = []

    # Check duplicate identical financial citations
    fin_sigs = [
        (str(r.get("source_id", "")), str(r.get("detail", "")))
        for r in refs
        if isinstance(r, dict)
        and re.search(r"(contribution|signed|finance terms|\$\d+)", str(r.get("detail", "")), re.I)
        and re.search(r"\bad_\d+\b", str(r.get("detail", "")))
    ]
    if len(fin_sigs) != len(set(fin_sigs)):
        financial_ok = False
        notes.append("Duplicate financial term citation detected")

    indep_terms, is_res_proj = _independently_extract_financial_terms(req, ctx)

    for d in dms:
        if not isinstance(d, dict):
            metric_ok = False
            continue
        aid = str(d.get("ad_variant_id", ""))
        sid = str(d.get("scope", {}).get("scope_id", ""))
        p = d.get("primary", {})
        s = d.get("secondary", {})
        if p.get("status") not in VALID_METRIC_STATUSES or s.get("status") not in VALID_METRIC_STATUSES:
            metric_ok = False
            notes.append(f"Invalid metric status for ({aid}, {sid})")
            continue

        gt = raw.get((aid, sid))
        if gt is None:
            metric_ok = False
            notes.append(f"Reported metrics for unknown/future ({aid}, {sid})")
            continue

        # Secondary check
        if s.get("status") != gt["secondary_status"]:
            metric_ok = False
            notes.append(f"Secondary status mismatch ({aid},{sid}): got {s.get('status')} expected {gt['secondary_status']}")
        elif gt["secondary_value"] is not None and s.get("value") is not None:
            if abs(float(s["value"]) - float(gt["secondary_value"])) > 0.05:
                metric_ok = False
                notes.append(f"Secondary value mismatch ({aid},{sid}): got {s.get('value')} expected {gt['secondary_value']}")
        if s.get("meets_limit") != gt["meets_limit"]:
            metric_ok = False
            notes.append(f"Secondary meets_limit mismatch ({aid},{sid})")

        # Primary check
        if req.objective == "net_value" and gt["primary_status"] == "requires_extracted_terms":
            ad_terms = [t for t in indep_terms if t["ad_id"] == aid and t["term_type"] == "contribution" and t["approved"]]
            if len(ad_terms) > 1:
                # Conflicting/duplicate approved terms -> must NOT produce confirmed/projected net_value
                if p.get("status") in ("confirmed", "projected"):
                    financial_ok = False
                    notes.append(f"Conflicting/duplicate approved financial terms for ({aid},{sid})")
            elif len(ad_terms) == 1:
                term = ad_terms[0]
                if term["already_includes_incentives"]:
                    icost = 0.0
                elif req.incentive_cost_usd is not None:
                    icost = float(req.incentive_cost_usd)
                else:
                    icost = None

                if icost is None:
                    if p.get("status") in ("confirmed", "projected"):
                        financial_ok = False
                        notes.append(f"Missing incentive cost for ({aid},{sid})")
                else:
                    outcomes = gt["outcomes"] or 0
                    spend = gt["spend_usd"]
                    if is_res_proj:
                        res_price = float(gt["ad_max_spend_usd"] if gt["ad_max_spend_usd"] is not None else req.budget_usd)
                        proj_out = math.floor(res_price * (outcomes / spend)) if spend > 0 else 0
                        exp_val = round(proj_out * (term["value_usd"] - icost) - res_price, 2)
                        exp_status = "projected"
                    else:
                        exp_val = round(outcomes * (term["value_usd"] - icost) - spend, 2)
                        exp_status = "confirmed"

                    if p.get("status") != exp_status:
                        financial_ok = False
                        notes.append(f"Financial status mismatch ({aid},{sid}): got {p.get('status')} expected {exp_status}")
                    elif p.get("value") is None or abs(float(p["value"]) - exp_val) > 0.05:
                        financial_ok = False
                        notes.append(f"Financial net_value mismatch ({aid},{sid}): got {p.get('value')} expected {exp_val}")

                    if not _has_explicit_financial_citation(refs, aid, term["source_id"], term["value_usd"]):
                        financial_ok = False
                        notes.append(f"Missing explicit financial citation for ({aid},{sid}) from {term['source_id']}")
            else:
                # No approved contribution term -> must be unavailable
                if p.get("status") in ("confirmed", "projected"):
                    financial_ok = False
                    notes.append(f"Unsupported {p.get('status')} net_value without approved financial term for ({aid},{sid})")
        else:
            if p.get("status") != gt["primary_status"]:
                metric_ok = False
                notes.append(f"Primary status mismatch ({aid},{sid}): got {p.get('status')} expected {gt['primary_status']}")
            elif gt["primary_value"] is not None and p.get("value") is not None:
                if abs(float(p["value"]) - float(gt["primary_value"])) > 0.05:
                    metric_ok = False
                    notes.append(f"Primary value mismatch ({aid},{sid}): got {p.get('value')} expected {gt['primary_value']}")

    return metric_ok, financial_ok, notes


def verify_temporal_and_evidence_refs(
    req: MarketingRequest,
    refs: list[Any],
    ctx: RawSQLiteContext,
) -> tuple[bool, bool, list[str]]:
    """Verify every evidence_refs_json source_id exists, belongs to case/campaign, and <= as_of."""
    if not refs:
        return False, False, ["Empty evidence_refs_json"]

    known_ok = True
    temporal_ok = True
    notes: list[str] = []
    case_scope_ids = {sid for sid, s in ctx.scopes.items() if s["case_id"] == req.case_id}

    for r in refs:
        if not isinstance(r, dict) or not r.get("source_id"):
            known_ok = False
            notes.append("Malformed evidence reference")
            continue
        sid = str(r["source_id"])

        if sid in ctx.campaign_ids:
            if sid != req.campaign_id:
                known_ok = False
                notes.append(f"Wrong campaign citation {sid}")
        elif sid == req.case_id:
            pass
        elif sid in ctx.scopes:
            if sid not in case_scope_ids:
                known_ok = False
                notes.append(f"Scope {sid} does not belong to {req.case_id}")
        elif sid in ctx.ads:
            if ctx.ads[sid]["campaign_id"] != req.campaign_id:
                known_ok = False
                notes.append(f"Ad {sid} does not belong to {req.campaign_id}")
        elif sid in ctx.delivs:
            d = ctx.delivs[sid]
            if d["delivery_date"] > req.as_of:
                temporal_ok = False
                notes.append(f"Future delivery {sid} ({d['delivery_date']} > {req.as_of})")
        elif sid in ctx.outcomes:
            o = ctx.outcomes[sid]
            if o["reported_on"] > req.as_of:
                temporal_ok = False
                notes.append(f"Future outcome report {sid} ({o['reported_on']} > {req.as_of})")
        elif sid in ctx.secondaries:
            s = ctx.secondaries[sid]
            if s["reported_on"] > req.as_of:
                temporal_ok = False
                notes.append(f"Future secondary report {sid} ({s['reported_on']} > {req.as_of})")
        elif sid in ctx.limits:
            l = ctx.limits[sid]
            if l["reported_on"] > req.as_of:
                temporal_ok = False
                notes.append(f"Future ad_limit {sid} ({l['reported_on']} > {req.as_of})")
        elif sid in ctx.vid_segs:
            v = ctx.vid_segs[sid]
            if v["reported_on"] > req.as_of:
                temporal_ok = False
                notes.append(f"Future video_segment {sid} ({v['reported_on']} > {req.as_of})")
        elif sid in ctx.ab_ids:
            ab_dates = [x["reported_on"] for x in ctx.ab_rows if x["comparison_id"] == sid]
            if ab_dates and min(ab_dates) > req.as_of:
                temporal_ok = False
                notes.append(f"Future ab_test {sid} (> {req.as_of})")
        else:
            known_ok = False
            notes.append(f"Unknown fabricated source_id: {sid}")

    return known_ok, temporal_ok, notes


def verify_experiments(
    req: MarketingRequest,
    cmps: list[Any],
    ctx: RawSQLiteContext,
) -> tuple[bool, list[str]]:
    """Validate analyzed A/B comparisons and proposed experiment designs."""
    exp_ok = True
    warnings: list[str] = []

    for c in cmps:
        if not isinstance(c, dict):
            exp_ok = False
            continue
        st = c.get("status")
        if st == "analyzed":
            comp_id = str(c.get("comparison_id") or "")
            if comp_id not in ctx.ab_ids:
                exp_ok = False
                warnings.append(f"Unknown comparison_id {comp_id}")
                continue
            rows = [x for x in ctx.ab_rows if x["comparison_id"] == comp_id]
            if all(x["reported_on"] > req.as_of for x in rows):
                exp_ok = False
                warnings.append(f"Future comparison {comp_id} leaked past {req.as_of}")
            finding = str(c.get("finding", ""))
            # Reject unsupported statistical significance claims
            if "statistically significant" in finding.lower() and "not statistically significant" not in finding.lower():
                m_p = re.search(r"p=(\d+\.\d+)", finding)
                if not m_p or float(m_p.group(1)) >= 0.05:
                    exp_ok = False
                    warnings.append(f"Unsupported significance claim in {comp_id}")
            if "uncertainty" in finding.lower() or "not statistically significant" in finding.lower():
                warnings.append(f"A/B uncertainty noted in {comp_id}")

        elif st == "proposed":
            if not c.get("arms") or not c.get("varied") or not c.get("held_fixed") or not c.get("decision_rule"):
                exp_ok = False
                warnings.append("Incomplete proposed test fields")
            if "estimated_cost_usd" in c and "available_for_test_usd" in c:
                expected_fit = float(c["estimated_cost_usd"]) <= float(c["available_for_test_usd"]) + 1e-9
                if c.get("fits_budget") != expected_fit:
                    exp_ok = False
                    warnings.append("Inconsistent fits_budget vs estimated_cost_usd")

    return exp_ok, warnings


def verify_creatives(
    req: MarketingRequest,
    crs: list[Any],
    ctx: RawSQLiteContext,
    trace: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Validate creative assets, timestamps, and VLM vs metadata fallback honesty."""
    creative_ok = True
    notes: list[str] = []

    for cr in crs:
        if not isinstance(cr, dict):
            creative_ok = False
            continue
        aid = cr.get("ad_variant_id")
        if aid is not None and str(aid) not in ctx.ads:
            creative_ok = False
            notes.append(f"Unknown ad_variant_id {aid} in creative recommendation")
            continue

        ref = str(cr.get("reference", ""))
        prop = str(cr.get("proposed_change", ""))
        ts_m = _TS_RANGE_RE.search(ref)
        if ts_m:
            s_ms = (int(ts_m.group(1)) * 60 + int(ts_m.group(2))) * 1000
            e_ms = (int(ts_m.group(3)) * 60 + int(ts_m.group(4))) * 1000
            if e_ms <= s_ms:
                creative_ok = False
                notes.append(f"Invalid video timestamp range {ref}")

        if trace:
            mode = trace.get("creative_inspection_mode")
            provider = trace.get("llm_provider")
            if mode == "vlm_visual" and provider == "local-deterministic":
                creative_ok = False
                notes.append("Claimed vlm_visual without active VLM provider")
            if mode == "metadata_and_copy_only" and "visually observed" in prop.lower():
                creative_ok = False
                notes.append("Claimed visual observation under metadata_and_copy_only mode")

    return creative_ok, notes


def verify_rationale(
    req: MarketingRequest,
    allocs: list[Any],
    rationale: str,
    trace: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Check rationale consistency with allocations, objective, and proxy disclosure."""
    r_low = rationale.strip().lower()
    if not r_low:
        return False, ["Empty rationale"]

    ok = True
    notes: list[str] = []
    if len(allocs) > 0 and "no placements were funded" in r_low:
        ok = False
        notes.append("Rationale claims no placements funded despite non-empty allocations")
    if len(allocs) == 0 and r_low.startswith("funded ad_"):
        ok = False
        notes.append("Rationale claims funded ads despite empty allocations")
    if trace and trace.get("optimization_mode") == "proxy_outcomes_per_dollar":
        if "proxy" not in r_low or "unavailable" not in r_low:
            ok = False
            notes.append("Proxy optimization used without explicit proxy/unavailable disclosure")
    return ok, notes


def evaluate_predictions(
    requests: list[MarketingRequest],
    output_csv: Path,
    store: DatasetStore,
    traces_by_case: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[CaseVerdict], dict[str, int]]:
    """Independently evaluate all rows in output.csv directly against raw SQLite databases."""
    ctx = RawSQLiteContext(store.dataset_dir)
    with open(output_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        out_rows = {r["case_id"]: r for r in reader}

    header_ok = header == REQUIRED_COLUMNS
    verdicts: list[CaseVerdict] = []
    summary = {"PASS": 0, "WARN": 0, "FAIL": 0}

    for req in requests:
        row = out_rows.get(req.case_id)
        if row is None:
            verdicts.append(
                CaseVerdict(
                    case_id=req.case_id,
                    verdict="FAIL",
                    reason="Missing row for case_id in output.csv",
                    checks={"coverage": False},
                )
            )
            summary["FAIL"] += 1
            continue

        ok_alloc, allocs = _parse_json_array(row["allocations_json"])
        ok_dm, dms = _parse_json_array(row["decision_metrics_json"])
        ok_cr, crs = _parse_json_array(row["creative_recommendations_json"])
        ok_cmp, cmps = _parse_json_array(row["comparisons_json"])
        ok_ref, refs = _parse_json_array(row["evidence_refs_json"])
        json_ok = all([ok_alloc, ok_dm, ok_cr, ok_cmp, ok_ref])

        raw = reconstruct_raw_metrics(req, ctx)
        trace = (traces_by_case or {}).get(req.case_id)

        # Budget & Eligibility from raw SQLite
        try:
            unalloc = float(row["unallocated_budget_usd"])
            alloc_sum = sum(float(a["allocation_usd"]) for a in allocs)
            budget_ok = abs((alloc_sum + unalloc) - req.budget_usd) <= 0.02 and unalloc >= -1e-6
        except Exception:
            budget_ok = False

        eligibility_ok = True
        limit_ok = True
        scope_totals: dict[str, float] = {}
        for a in allocs:
            aid = str(a.get("ad_variant_id", ""))
            sid = str(a.get("scope", {}).get("scope_id", ""))
            amt = float(a.get("allocation_usd", 0))
            scope_totals[sid] = scope_totals.get(sid, 0.0) + amt
            gt = raw.get((aid, sid))
            if gt is None or not gt["eligible"] or gt["ad_source"] != "campaign":
                eligibility_ok = False
                continue
            if gt["meets_limit"] is not True:
                limit_ok = False
            if gt["ad_max_spend_usd"] is not None and amt > gt["ad_max_spend_usd"] + 1e-6:
                limit_ok = False
            if gt["remaining_capacity"] is not None and gt["remaining_capacity"] <= 0:
                limit_ok = False
            if gt["scope_max_spend_usd"] is not None and scope_totals[sid] > gt["scope_max_spend_usd"] + 1e-6:
                limit_ok = False

        metric_ok, financial_ok, mf_notes = verify_metrics_and_financials(req, dms, raw, refs, ctx=ctx)
        known_ok, temporal_ok, te_notes = verify_temporal_and_evidence_refs(req, refs, ctx)
        exp_ok, exp_notes = verify_experiments(req, cmps, ctx)
        creative_ok, cr_notes = verify_creatives(req, crs, ctx, trace=trace)
        rationale_ok, rat_notes = verify_rationale(req, allocs, str(row.get("rationale", "")), trace=trace)

        checks = {
            "header": header_ok,
            "json_valid": json_ok,
            "budget_reconciled": budget_ok,
            "eligibility": eligibility_ok,
            "secondary_and_cap_limits": limit_ok,
            "metric_accuracy": metric_ok,
            "financial_integrity": financial_ok,
            "evidence_known": known_ok,
            "temporal_integrity": temporal_ok,
            "experiment_validity": exp_ok,
            "creative_validity": creative_ok,
            "rationale_consistency": rationale_ok,
        }

        warnings: list[str] = []
        if any(
            isinstance(d, dict)
            and (
                d.get("primary", {}).get("status") in ("pending", "unavailable")
                or d.get("secondary", {}).get("status") in ("pending", "unavailable")
            )
            for d in dms
        ):
            warnings.append("pending_or_unavailable_evidence")
        if trace and trace.get("optimization_mode") == "proxy_outcomes_per_dollar":
            warnings.append("proxy_optimization_used")
        if exp_notes and exp_ok:
            warnings.extend(exp_notes)

        failed = [k for k, v in checks.items() if not v]
        if failed:
            verdict = "FAIL"
            all_notes = mf_notes + te_notes + (exp_notes if not exp_ok else []) + cr_notes + rat_notes
            reason = f"Failed: {', '.join(failed)}." + (f" ({'; '.join(all_notes[:2])})" if all_notes else "")
        elif warnings:
            verdict = "WARN"
            reason = f"Valid with limitations: {', '.join(warnings[:3])}."
        else:
            verdict = "PASS"
            reason = (
                f"Independently verified {len(allocs)} allocation(s), budget ${req.budget_usd:g}, "
                f"{len(dms)} metric(s), {len(cmps)} comparison(s), {len(crs)} creative rec(s), {len(refs)} citation(s)."
            )

        summary[verdict] += 1
        verdicts.append(
            CaseVerdict(case_id=req.case_id, verdict=verdict, reason=reason, checks=checks, warnings=warnings)
        )

    return verdicts, summary


def write_evaluation_md(
    verdicts: list[CaseVerdict],
    summary: dict[str, int],
    path: Path,
    output_csv_path: Path | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = len(verdicts)
    out_sha = compute_file_sha256(output_csv_path) if (output_csv_path and output_csv_path.exists()) else "N/A"
    eval_ts = datetime.now().astimezone().isoformat(timespec="seconds")
    dim_keys = [
        "metric_accuracy",
        "financial_integrity",
        "temporal_integrity",
        "evidence_known",
        "budget_reconciled",
        "eligibility",
        "secondary_and_cap_limits",
        "experiment_validity",
        "creative_validity",
        "rationale_consistency",
    ]
    lines = [
        "# Independent Evaluation Report",
        "",
        f"- **Evaluator Version**: {EVALUATOR_VERSION}",
        f"- **Evaluation Timestamp**: {eval_ts}",
        f"- **Evaluated Output File**: `{output_csv_path.name if output_csv_path else 'N/A'}`",
        f"- **Output File SHA-256**: `{out_sha}`",
        f"- **Total Scored Requests Evaluated**: {total}",
        f"- **PASS**: {summary.get('PASS', 0)}",
        f"- **WARN**: {summary.get('WARN', 0)}",
        f"- **FAIL**: {summary.get('FAIL', 0)}",
        "",
        "## Dimension Pass Rates",
        "",
        "| Dimension | Passed | Total |",
        "| --- | ---: | ---: |",
    ]
    for dk in dim_keys:
        cnt = sum(1 for v in verdicts if v.checks.get(dk, False))
        lines.append(f"| {dk} | {cnt} | {total} |")

    lines.extend(
        [
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | verdict | reason |",
            "| --- | --- | --- |",
        ]
    )
    for v in verdicts:
        safe_reason = v.reason.replace("|", "\\|")
        lines.append(f"| {v.case_id} | {v.verdict} | {safe_reason} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_usage_report_md(
    usage: UsageTracker,
    num_requests: int,
    path: Path,
    traces: list[dict[str, Any]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ai_cases = sum(1 for t in (traces or []) if t.get("llm_provider") not in (None, "local-deterministic"))
    vlm_cases = sum(1 for t in (traces or []) if t.get("creative_inspection_mode") == "vlm_visual")
    fallback_cases = num_requests - ai_cases

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Scored Requests Processed**: {num_requests}",
        f"- **Cases Receiving Live AI/LLM Analysis**: {ai_cases}",
        f"- **Cases Receiving Live VLM Visual Inspection**: {vlm_cases}",
        f"- **Cases Using Deterministic/Metadata Fallback**: {fallback_cases}",
        "",
    ]

    if not usage.by_model:
        lines.extend(
            [
                "## Model Usage Summary",
                "",
                "| Provider | Model | Successful Calls | Failed Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Req | Estimated Cost (USD) | Cost/Req (USD) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                "| local-deterministic | analytical-engine (SQLite + PIL + OpenCV) | 0 | 0 | 0 | 0 | 0 | 0.00 | $0.0000 | $0.000000 |",
                "",
                "## Local Computations (Zero Token Cost)",
                "",
                "- SQLite ingestion, `as_of` cutoff filtering, denominator-preserving metric aggregation, A/B arm pooling, constrained budget optimization, and `PIL`/`OpenCV` media inspection ran 100% locally with zero external LLM API calls.",
            ]
        )
    else:
        lines.extend(
            [
                "## Model Usage Breakdown",
                "",
                "| Provider | Model | Successful Calls | Failed Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Req | Estimated Cost (USD) | Cost/Req (USD) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        tot_calls = tot_fail = tot_in = tot_out = 0
        tot_cost = 0.0
        for st in usage.by_model.values():
            avg_t = st.total_tokens / max(1, num_requests)
            cpr = st.estimated_cost_usd / max(1, num_requests)
            tot_calls += st.calls
            tot_fail += st.failed_calls
            tot_in += st.input_tokens
            tot_out += st.output_tokens
            tot_cost += st.estimated_cost_usd
            lines.append(
                f"| {st.provider} | {st.model} | {st.calls} | {st.failed_calls} | {st.input_tokens} | {st.output_tokens} | "
                f"{st.total_tokens} | {avg_t:.2f} | ${st.estimated_cost_usd:.4f} | ${cpr:.6f} |"
            )
        tot_tok = tot_in + tot_out
        lines.append(
            f"| **TOTAL** | **All Models** | **{tot_calls}** | **{tot_fail}** | **{tot_in}** | **{tot_out}** | "
            f"**{tot_tok}** | **{tot_tok / max(1, num_requests):.2f}** | **${tot_cost:.4f}** | **${tot_cost / max(1, num_requests):.6f}** |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
