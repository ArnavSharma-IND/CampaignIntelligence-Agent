"""Constrained budget allocation optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from analytics.metrics_engine import AdScopeMetrics
from tools.db_tools import MarketingRequest


@dataclass
class OptimizationResult:
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: float
    decision_metrics: list[dict[str, Any]]
    funded_keys: set[tuple[str, str]]
    has_pending_or_missing: bool
    optimization_mode: str = "objective_direct"


def _score_candidate(req: MarketingRequest, m: AdScopeMetrics) -> tuple[bool, float]:
    """Return (is_fundable, priority_score_higher_is_better)."""
    if not m.eligible:
        return False, -1e9
    if m.ad_source != "campaign":
        return False, -1e9
    if m.secondary.get("status") != "confirmed" or m.secondary.get("meets_limit") is not True:
        return False, -1e9

    # Check effective cap
    cap = _effective_cap(m)
    if cap <= 0:
        return False, -1e9
    if m.remaining_capacity is not None and m.remaining_capacity <= 0:
        return False, -1e9

    p_status = m.primary.get("status")
    p_val = m.primary.get("value")

    if req.objective == "net_value":
        # If financial inputs were missing, net_value is unavailable: fall back to
        # defensible confirmed outcome yield per dollar without fabricating ROI.
        if p_status == "unavailable" and m.qualifying_outcomes is not None:
            if m.qualifying_outcomes <= 0 or m.spend_usd <= 0:
                return False, -1e9
            return True, m.qualifying_outcomes / m.spend_usd
        if p_status not in ("confirmed", "projected") or p_val is None:
            return False, -1e9
        pval = float(p_val)
        if pval <= 0 or m.spend_usd <= 0:
            return False, -1e9
        return True, pval / m.spend_usd

    if p_status != "confirmed" or p_val is None:
        return False, -1e9

    pval = float(p_val)
    if req.objective == "cost_per_outcome":
        if pval <= 0:
            return False, -1e9
        return True, 1.0 / pval
    if req.objective == "max_confirmed_outcomes":
        if m.spend_usd <= 0 or pval <= 0:
            return False, -1e9
        return True, pval / m.spend_usd
    return False, -1e9


def _effective_cap(m: AdScopeMetrics) -> float:
    caps = [c for c in (m.scope_max_spend_usd, m.ad_max_spend_usd) if c is not None]
    return min(caps) if caps else 1e12


def optimize_budget(
    req: MarketingRequest,
    metrics_list: list[AdScopeMetrics],
) -> OptimizationResult:
    """Allocate remaining budget across eligible, limit-compliant ad x scope pairs."""
    remaining = float(req.budget_usd)
    scored: list[tuple[float, AdScopeMetrics]] = []
    has_pending_or_missing = False
    used_proxy = False

    decision_metrics: list[dict[str, Any]] = []
    for m in metrics_list:
        if m.primary.get("status") in ("pending", "unavailable") or m.secondary.get("status") in (
            "pending",
            "unavailable",
        ):
            has_pending_or_missing = True

        if m.ad_source == "campaign":
            entry: dict[str, Any] = {
                "ad_variant_id": m.ad_id,
                "scope": {"scope_id": m.scope_id},
                "spend_usd": m.spend_usd,
                "qualifying_outcomes": m.qualifying_outcomes,
                "primary": m.primary,
                "secondary": m.secondary,
            }
            decision_metrics.append(entry)

        ok, score = _score_candidate(req, m)
        if ok:
            if req.objective == "net_value" and m.primary.get("status") == "unavailable":
                used_proxy = True
            scored.append((score, m))

    # Deterministic tie-breaking: highest score, then lowest spend, then scope_id, ad_id
    scored.sort(key=lambda x: (-x[0], x[1].spend_usd, x[1].scope_id, x[1].ad_id))

    allocations: list[dict[str, Any]] = []
    funded_keys: set[tuple[str, str]] = set()
    scope_remaining: dict[str, float] = {}
    for _, m in scored:
        if m.scope_id not in scope_remaining:
            scope_remaining[m.scope_id] = (
                m.scope_max_spend_usd if m.scope_max_spend_usd is not None else 1e12
            )

    for _, m in scored:
        if remaining <= 1e-6:
            break
        s_rem = scope_remaining.get(m.scope_id, 0.0)
        if s_rem <= 1e-6:
            continue
        ad_cap = m.ad_max_spend_usd if m.ad_max_spend_usd is not None else 1e12
        cap = min(s_rem, ad_cap)
        amt = round(min(remaining, cap), 2)
        if amt <= 0:
            continue
        if amt == int(amt):
            amt = int(amt)
        allocations.append(
            {
                "ad_variant_id": m.ad_id,
                "scope": {"scope_id": m.scope_id},
                "allocation_usd": amt,
            }
        )
        funded_keys.add((m.ad_id, m.scope_id))
        scope_remaining[m.scope_id] = round(s_rem - float(amt), 2)
        remaining = round(remaining - float(amt), 2)

    unallocated = round(max(0.0, remaining), 2)
    if unallocated == int(unallocated):
        unallocated = int(unallocated)

    return OptimizationResult(
        allocations=allocations,
        unallocated_budget_usd=unallocated,
        decision_metrics=decision_metrics,
        funded_keys=funded_keys,
        has_pending_or_missing=has_pending_or_missing,
        optimization_mode="proxy_outcomes_per_dollar" if used_proxy else "objective_direct",
    )
