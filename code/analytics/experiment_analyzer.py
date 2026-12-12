"""A/B comparison analyzer and future experiment designer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from analytics.metrics_engine import AdScopeMetrics, _check_limit, _is_settled
from tools.db_tools import DatasetStore, MarketingRequest


@dataclass
class ExperimentAnalysis:
    comparisons: list[dict[str, Any]]
    evidence_refs: list[dict[str, str]]


def two_proportion_p_value(k1: int, n1: int, k2: int, n2: int) -> float | None:
    """Two-sided z-test p-value for two proportions; returns None if denominators <= 0."""
    if n1 <= 0 or n2 <= 0:
        return None
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    if se <= 1e-12:
        return 1.0
    z = abs((k1 / n1) - (k2 / n2)) / se
    return math.erfc(z / math.sqrt(2.0))


def analyze_ab_tests(
    req: MarketingRequest,
    store: DatasetStore,
    case_metrics: list[AdScopeMetrics],
) -> ExperimentAnalysis:
    """Analyze completed A/B comparisons visible at req.as_of, pooling multi-delivery arms."""
    all_delivery_ids = [did for m in case_metrics for did in m.delivery_ids]
    ab_df = store.get_ab_tests_for_deliveries(all_delivery_ids, req.as_of)

    comparisons: list[dict[str, Any]] = []
    refs: list[dict[str, str]] = []

    if not ab_df.empty:
        for comp_id, comp_df in ab_df.groupby("comparison_id", sort=True):
            comp_id = str(comp_id)
            arms: list[str] = []
            arm_summaries: list[str] = []
            arm_stats: list[tuple[int | None, int]] = []
            changed_texts = comp_df["changed_element"].dropna().unique().tolist()
            fixed_texts = comp_df["held_fixed"].dropna().unique().tolist()

            for arm_id, arm_df in comp_df.groupby("arm_id", sort=True):
                arm_id = str(arm_id)
                arms.append(arm_id)
                arm_dids = [str(d) for d in arm_df["delivery_id"].tolist()]

                # Pool deliveries in this arm
                deliv_rows = store.delivery_report[
                    (store.delivery_report["delivery_id"].isin(arm_dids))
                    & (store.delivery_report["delivery_date"] <= req.as_of)
                ]
                spend = float(deliv_rows["spend_usd"].fillna(0).sum()) if not deliv_rows.empty else 0.0
                impr = int(deliv_rows["impressions"].fillna(0).sum()) if not deliv_rows.empty else 0

                # Pool outcomes
                out_frames = [store.get_outcomes_for_delivery(d, req.as_of) for d in arm_dids]
                out_df = pd.concat(out_frames, ignore_index=True) if out_frames else pd.DataFrame()
                outcomes = None
                if not out_df.empty:
                    m_out = out_df[
                        (out_df["event"] == req.success_event) & (out_df["stage"] == "outcome")
                    ]
                    if m_out.empty:
                        m_out = out_df[out_df["event"] == req.success_event]
                    if not m_out.empty and all(
                        _is_settled(r["settles_on"], req.as_of) and pd.notna(r["count"])
                        for _, r in m_out.iterrows()
                    ):
                        outcomes = int(m_out["count"].sum())

                # Pool secondary
                sec_frames = [store.get_secondary_for_delivery(d, req.as_of) for d in arm_dids]
                sec_df = pd.concat(sec_frames, ignore_index=True) if sec_frames else pd.DataFrame()
                sec_pct = None
                sec_pass = None
                sec_counts = ""
                if not sec_df.empty:
                    m_sec = sec_df[sec_df["metric"] == req.secondary_metric]
                    if not m_sec.empty and all(
                        _is_settled(r["settles_on"], req.as_of)
                        and pd.notna(r["numerator"])
                        and pd.notna(r["denominator"])
                        for _, r in m_sec.iterrows()
                    ):
                        num = int(m_sec["numerator"].sum())
                        den = int(m_sec["denominator"].sum())
                        if den > 0:
                            sec_pct = round((num / den) * 100.0, 2)
                            sec_pass = _check_limit(sec_pct, req.secondary_operator, req.secondary_limit_pct)
                            sec_counts = f" ({num}/{den})"

                if outcomes is not None and outcomes > 0:
                    cpo = round(spend / outcomes, 2)
                    prim_str = f"${cpo:.2f}/outcome ({outcomes} outcomes on ${spend:.0f} spend)"
                elif outcomes == 0:
                    prim_str = f"0 outcomes on ${spend:.0f} spend"
                else:
                    prim_str = f"pending outcomes (${spend:.0f} spend)"

                if sec_pct is not None:
                    status_str = "PASS" if sec_pass else "FAIL"
                    sec_str = f"{req.secondary_metric}={sec_pct}%{sec_counts} [{status_str} {req.secondary_operator} {req.secondary_limit_pct}%]"
                else:
                    sec_str = f"{req.secondary_metric}=pending"

                arm_stats.append((outcomes, impr))
                arm_summaries.append(f"{arm_id} (deliveries {','.join(arm_dids)}): {prim_str}, {sec_str}")

            varied = _summarize_list(changed_texts, fallback="ad variant")
            held_fixed = _summarize_list(fixed_texts, fallback="audience, placement, spend")
            uncertainty_note = ""
            if len(arm_stats) == 2:
                (o1, n1), (o2, n2) = arm_stats
                if o1 is None or o2 is None:
                    uncertainty_note = " | Uncertainty: at least one arm has pending outcomes."
                elif min(o1, o2) < 15:
                    uncertainty_note = f" | Uncertainty: small sample (outcomes {o1} vs {o2}); not statistically conclusive."
                else:
                    pval = two_proportion_p_value(o1, n1, o2, n2)
                    if pval is not None:
                        sig_lbl = "statistically significant (p<0.05)" if pval < 0.05 else "not statistically significant (p>=0.05)"
                        uncertainty_note = f" | Rate test: p={pval:.3f} ({sig_lbl})."
            finding = " | ".join(arm_summaries) + uncertainty_note
            comparisons.append(
                {
                    "status": "analyzed",
                    "comparison_id": comp_id,
                    "arms": arms,
                    "varied": varied,
                    "held_fixed": held_fixed,
                    "finding": finding,
                }
            )
            refs.append(
                {
                    "source_id": comp_id,
                    "detail": f"Completed A/B comparison {comp_id} across arms {', '.join(arms)}.",
                }
            )

    return ExperimentAnalysis(comparisons=comparisons, evidence_refs=refs)


def _summarize_list(texts: list[str], fallback: str) -> list[str]:
    if not texts:
        return [fallback]
    # Keep concise unique clauses
    out: list[str] = []
    for t in texts:
        t = str(t).strip()
        if t and t not in out:
            out.append(t[:180])
    return out[:2]


_TEST_REQUEST_RE = re.compile(
    r"\b(propose|test|experiment|follow-up|next test|a/b|ab test|opening-shot|cut that opens)\b",
    re.IGNORECASE,
)
_PER_ARM_COST_RE = re.compile(
    r"\$\s*(\d+(?:\.\d+)?)\s*(?:of\s+media\s+)?(?:per|each)\s+arm"
    r"|(?:per|each)\s+arm\s*(?:of|at|is|:)?\s*\$\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_SETUP_FEE_RE = re.compile(
    r"(?:one-time|setup|fixed)\s+(?:cost|fee)?\s*\$\s*(\d+(?:\.\d+)?)"
    r"|\$\s*(\d+(?:\.\d+)?)\s*(?:one-time\s+)?(?:setup|fixed)\s+(?:cost|fee)",
    re.IGNORECASE,
)
_EXPLICIT_TEST_TOTAL_RE = re.compile(
    r"(?:test|experiment|comparison)\s+(?:costs?|requires?|total(?:s|ing)?)\s+\$\s*(\d+(?:\.\d+)?)(?!\s*(?:of\s+media\s+)?(?:per|each)\s+arm)",
    re.IGNORECASE,
)
_DAYS_RE = re.compile(r"(\d+)\s*(?:day|days)", re.IGNORECASE)


def extract_proposed_test_cost(question: str) -> float | None:
    """Extract explicit 2-arm test cost (+ optional setup fee) without confusing campaign budget."""
    arm_match = _PER_ARM_COST_RE.search(question)
    if arm_match:
        arm_cost = float(arm_match.group(1) or arm_match.group(2))
        total = 2.0 * arm_cost
        fee_match = _SETUP_FEE_RE.search(question)
        if fee_match:
            total += float(fee_match.group(1) or fee_match.group(2))
        return round(total, 2)

    total_match = _EXPLICIT_TEST_TOTAL_RE.search(question)
    if total_match:
        total = float(total_match.group(1))
        fee_match = _SETUP_FEE_RE.search(question)
        if fee_match:
            total += float(fee_match.group(1) or fee_match.group(2))
        return round(total, 2)

    return None


def maybe_propose_test(
    req: MarketingRequest,
    unallocated_budget_usd: float,
    has_pending_or_missing: bool,
    creative_hint: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Propose a structured future A/B test when requested or when evidence is pending/incomplete."""
    asks_for_test = bool(_TEST_REQUEST_RE.search(req.question))
    if not asks_for_test and not has_pending_or_missing:
        return None

    if creative_hint:
        arms = ["current creative", f"variant: {creative_hint.get('proposed_change', 'updated opening')[:70]}"]
        varied = [creative_hint.get("element", "creative element")]
    else:
        arms = ["control variant", "treatment variant"]
        varied = ["creative variant"]

    prop: dict[str, Any] = {
        "status": "proposed",
        "comparison_id": None,
        "arms": arms,
        "varied": varied,
        "held_fixed": ["audience", "placement", "offer", "equal arm spend"],
        "hypothesis": (
            f"Changing {varied[0]} while holding audience, placement, offer, and arm spend fixed "
            f"will improve {req.objective} without violating {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
        ),
        "decision_rule": (
            f"Switch if treatment improves {req.objective} and keeps "
            f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% after both arms settle."
        ),
    }

    # Context-aware test pricing extraction (returns None when unknown)
    missing_info: list[str] = []
    est = extract_proposed_test_cost(req.question)
    if est is not None:
        prop["estimated_cost_usd"] = est
        prop["available_for_test_usd"] = round(unallocated_budget_usd, 2)
        prop["fits_budget"] = est <= unallocated_budget_usd + 1e-9
    else:
        missing_info.append("explicit per-arm or total test cost")

    if missing_info:
        prop["missing_information"] = missing_info

    # Check deadline feasibility if decision_deadline is set and days mentioned
    if req.decision_deadline and req.as_of:
        try:
            d_as = datetime.strptime(req.as_of, "%Y-%m-%d")
            d_dl = datetime.strptime(req.decision_deadline, "%Y-%m-%d")
            days_avail = (d_dl - d_as).days
            days_mentioned = [int(x) for x in _DAYS_RE.findall(req.question)]
            if days_mentioned:
                needed = max(days_mentioned)
                prop["fits_deadline"] = needed <= days_avail
        except ValueError:
            pass

    return prop
