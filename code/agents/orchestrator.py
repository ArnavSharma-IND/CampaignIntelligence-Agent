"""Coordinated multi-agent workflow for campaign intelligence & budget optimization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agents.llm_client import LLMClient
from agents.request_interpreter import interpret_request
from analytics.experiment_analyzer import analyze_ab_tests, maybe_propose_test
from analytics.metrics_engine import AdScopeMetrics, compute_case_metrics
from config import AppConfig
from multimodal.creative_inspector import CreativeInspector
from optimization.budget_optimizer import optimize_budget
from prompts.system_prompts import RATIONALE_SYSTEM_PROMPT
from retrieval.brief_retriever import BriefRetriever
from tools.db_tools import DatasetStore, MarketingRequest


@dataclass
class CasePlanResult:
    row: dict[str, Any]
    trace: dict[str, Any]


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _dedup_refs(refs: list[dict[str, str]], limit: int = 35) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for r in refs:
        sid = str(r.get("source_id", "")).strip()
        det = str(r.get("detail", "")).strip()
        if not sid or (sid, det) in seen:
            continue
        seen.add((sid, det))
        out.append({"source_id": sid, "detail": det})
        if len(out) >= limit:
            break
    return out


class CampaignOrchestrator:
    def __init__(
        self,
        cfg: AppConfig,
        store: DatasetStore,
        briefs: BriefRetriever,
        creative: CreativeInspector,
        llm: LLMClient,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.briefs = briefs
        self.creative = creative
        self.llm = llm

    def run_case(self, req: MarketingRequest) -> CasePlanResult:
        # 1. Campaign Researcher & Structured Request Interpreter
        brief = self.briefs.get(req.campaign_id)
        structured_brief = interpret_request(req, brief, self.store)
        refs: list[dict[str, str]] = [
            {
                "source_id": req.case_id,
                "detail": (
                    f"Objective {req.objective} ({req.success_event}); budget ${req.budget_usd:g}; "
                    f"secondary {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}% as of {req.as_of}."
                ),
            }
        ]
        if brief:
            refs.append(
                {
                    "source_id": brief.campaign_id,
                    "detail": f"Brief '{brief.title}' ({brief.filepath}): {brief.primary_metric[:140]}",
                }
            )
        for ft in structured_brief.extracted_financial_terms:
            if ft.approved and ft.term_type == "contribution":
                eff_str = f"effective {ft.effective_on}" if ft.effective_on else "effective date unspecified"
                inc_str = (
                    "incentives/returns already included"
                    if ft.already_includes_incentives
                    else "before per-order incentive"
                )
                status_str = "projected" if structured_brief.is_reservation_projection else "confirmed"
                refs.append(
                    {
                        "source_id": ft.source_id,
                        "detail": (
                            f"Signed {ft.term_type} for {ft.ad_id}: ${ft.value_usd:.2f} USD/unit "
                            f"({eff_str}, {inc_str}, status={status_str}). Quote: {ft.evidence_quote[:90]}"
                        ),
                    }
                )

        # 2. Performance Analyst
        metrics_list: list[AdScopeMetrics] = compute_case_metrics(
            req, self.store, structured_brief=structured_brief
        )
        for m in metrics_list:
            refs.extend(m.evidence_refs)

        # 3. Budget Strategist
        opt = optimize_budget(req, metrics_list)

        # 4. Creative Analyst
        creative_res = self.creative.analyze_case_creatives(req, self.store, metrics_list)
        refs.extend(creative_res.evidence_refs)

        # 5. Experiment Analyst
        exp_res = analyze_ab_tests(req, self.store, metrics_list)
        refs.extend(exp_res.evidence_refs)
        comparisons = list(exp_res.comparisons)

        first_creative = creative_res.recommendations[0] if creative_res.recommendations else None
        proposed = maybe_propose_test(
            req=req,
            unallocated_budget_usd=float(opt.unallocated_budget_usd),
            has_pending_or_missing=opt.has_pending_or_missing,
            creative_hint=first_creative,
        )
        if proposed:
            comparisons.append(proposed)

        final_refs = _dedup_refs(refs)

        # 6. Plan Generator (LLM rationale if enabled, else deterministic grounded synthesis)
        rationale = self._build_rationale(req, opt, metrics_list, comparisons, creative_res.recommendations)

        row = {
            "case_id": req.case_id,
            "allocations_json": _compact_json(opt.allocations),
            "unallocated_budget_usd": opt.unallocated_budget_usd,
            "decision_metrics_json": _compact_json(opt.decision_metrics),
            "creative_recommendations_json": _compact_json(creative_res.recommendations),
            "comparisons_json": _compact_json(comparisons),
            "evidence_refs_json": _compact_json(final_refs),
            "rationale": rationale,
        }

        trace = {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of,
            "budget_usd": req.budget_usd,
            "optimization_mode": opt.optimization_mode,
            "creative_inspection_mode": creative_res.inspection_mode,
            "num_ad_scope_candidates": len(metrics_list),
            "num_allocations": len(opt.allocations),
            "allocated_usd": round(sum(float(a["allocation_usd"]) for a in opt.allocations), 2),
            "unallocated_budget_usd": opt.unallocated_budget_usd,
            "num_comparisons": len(comparisons),
            "num_creative_recs": len(creative_res.recommendations),
            "num_evidence_refs": len(final_refs),
            "llm_provider": self.llm.active_provider,
            "llm_model": self.llm.active_model,
        }
        return CasePlanResult(row=row, trace=trace)

    def _build_rationale(
        self,
        req: MarketingRequest,
        opt: Any,
        metrics_list: list[AdScopeMetrics],
        comparisons: list[dict[str, Any]],
        creative_recs: list[dict[str, Any]],
    ) -> str:
        if self.llm.is_llm_active:
            payload = {
                "case_id": req.case_id,
                "objective": req.objective,
                "budget_usd": req.budget_usd,
                "allocations": opt.allocations,
                "unallocated_budget_usd": opt.unallocated_budget_usd,
                "comparisons": comparisons[:2],
                "creative_recommendations": creative_recs[:2],
            }
            llm_text = self.llm.generate_text(
                RATIONALE_SYSTEM_PROMPT,
                json.dumps(payload, ensure_ascii=False),
            )
            if llm_text:
                return llm_text

        # Deterministic grounded rationale
        parts: list[str] = []
        if opt.allocations:
            alloc_desc = ", ".join(
                f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})"
                for a in opt.allocations
            )
            if opt.optimization_mode == "proxy_outcomes_per_dollar":
                parts.append(
                    f"Funded {alloc_desc} using a proxy ranking of confirmed qualifying outcomes per dollar "
                    f"(not financial ROI; monetary net_value was unavailable) while meeting "
                    f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}% as of {req.as_of}."
                )
            else:
                parts.append(
                    f"Funded {alloc_desc} based on {req.objective} performance "
                    f"and {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}% compliance as of {req.as_of}."
                )
        else:
            parts.append(
                f"No placements were funded as of {req.as_of} because no eligible campaign ad met both "
                f"confirmed {req.objective} and {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}% requirements."
            )

        if float(opt.unallocated_budget_usd) > 0:
            reasons: list[str] = []
            if any(not m.eligible for m in metrics_list):
                reasons.append("ineligible scopes")
            if any(m.secondary.get("meets_limit") is False for m in metrics_list):
                reasons.append("secondary-limit failures")
            if opt.has_pending_or_missing:
                reasons.append("pending/unsettled reports")
            if opt.allocations:
                reasons.append("scope/ad spend caps")
            reason_str = ", ".join(reasons) if reasons else "evidence and cap constraints"
            parts.append(f"Left ${opt.unallocated_budget_usd} unallocated due to {reason_str}.")

        if comparisons:
            c0 = comparisons[0]
            if c0.get("status") == "analyzed":
                parts.append(f"Used completed comparison {c0['comparison_id']}.")
            elif c0.get("status") == "proposed":
                parts.append("Proposed a follow-up A/B test to resolve remaining uncertainty.")

        return " ".join(parts)
