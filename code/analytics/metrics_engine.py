"""Deterministic performance metric reconstruction with strict cutoff & denominator rules."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from tools.db_tools import DatasetStore, MarketingRequest

if TYPE_CHECKING:
    from agents.request_interpreter import StructuredRequestBrief


@dataclass
class AdScopeMetrics:
    ad_id: str
    ad_source: str
    scope_id: str
    eligible: bool
    scope_max_spend_usd: float | None
    ad_max_spend_usd: float | None
    remaining_capacity: int | None
    limit_reason: str
    delivery_ids: list[str]
    spend_usd: float
    impressions: int
    clicks: int
    interactions: int
    video_starts: int
    qualifying_outcomes: int | None
    primary: dict[str, Any]
    secondary: dict[str, Any]
    sec_numerator: int | None
    sec_denominator: int | None
    evidence_refs: list[dict[str, str]] = field(default_factory=list)
    # Dimension metadata for explanation
    country: str = ""
    region: str = ""
    audience: str = ""
    platform: str = ""
    channel: str = ""


def _is_settled(settles_on: Any, as_of: str) -> bool:
    if settles_on is None or (isinstance(settles_on, float) and pd.isna(settles_on)):
        return True
    s = str(settles_on).strip()
    if not s or s.lower() == "none":
        return True
    return s <= as_of


def _check_limit(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    return False


def compute_case_metrics(
    req: MarketingRequest,
    store: DatasetStore,
    structured_brief: "StructuredRequestBrief | None" = None,
) -> list[AdScopeMetrics]:
    """Reconstruct all ad x scope metrics visible at req.as_of."""
    scopes_df = store.get_case_scopes(req.case_id)
    results: list[AdScopeMetrics] = []

    for _, scope_row in scopes_df.iterrows():
        scope_id = str(scope_row["scope_id"])
        eligible = bool(int(scope_row["eligible"]) == 1)
        scope_cap = (
            float(scope_row["max_spend_usd"])
            if pd.notna(scope_row["max_spend_usd"])
            else None
        )

        deliveries = store.get_deliveries_for_scope(scope_id, req.as_of)
        if deliveries.empty:
            continue

        for ad_id, ad_deliv in deliveries.groupby("ad_id", sort=True):
            ad_id = str(ad_id)
            ad_info = store.get_ad(ad_id) or {}
            ad_source = str(ad_info.get("ad_source", "campaign"))
            delivery_ids = [str(d) for d in ad_deliv["delivery_id"].tolist()]

            spend = float(ad_deliv["spend_usd"].fillna(0).sum())
            impressions = int(ad_deliv["impressions"].fillna(0).sum())
            clicks = int(ad_deliv["clicks"].fillna(0).sum())
            interactions = int(ad_deliv["interactions"].fillna(0).sum())
            video_starts = int(ad_deliv["video_starts"].fillna(0).sum())

            refs: list[dict[str, str]] = []
            for _, drow in ad_deliv.iterrows():
                refs.append(
                    {
                        "source_id": str(drow["delivery_id"]),
                        "detail": (
                            f"{ad_id} in {scope_row['region']} ({scope_id}) on {drow['delivery_date']}: "
                            f"${float(drow['spend_usd']):.2f} spent, {int(drow['impressions'])} impr, {int(drow['clicks'])} clicks."
                        ),
                    }
                )

            # Ad limits
            limits_df = store.get_ad_limits(scope_id, ad_id, req.as_of)
            ad_cap: float | None = None
            rem_cap: int | None = None
            limit_reason = ""
            if not limits_df.empty:
                last_lim = limits_df.iloc[-1]
                if pd.notna(last_lim["max_spend_usd"]):
                    ad_cap = float(last_lim["max_spend_usd"])
                if pd.notna(last_lim["remaining_capacity"]):
                    rem_cap = int(last_lim["remaining_capacity"])
                limit_reason = str(last_lim["reason"] or "")
                refs.append(
                    {
                        "source_id": str(last_lim["limit_id"]),
                        "detail": limit_reason or f"Ad spend cap ${ad_cap} for {ad_id} in {scope_id}.",
                    }
                )

            # Outcome reports
            out_frames = [store.get_outcomes_for_delivery(did, req.as_of) for did in delivery_ids]
            out_df = pd.concat(out_frames, ignore_index=True) if out_frames else pd.DataFrame()

            outcomes_total: int | None = None
            outcome_status = "unavailable"
            if not out_df.empty:
                matched = out_df[
                    (out_df["event"] == req.success_event)
                    & (out_df["stage"] == "outcome")
                ]
                if matched.empty:
                    matched = out_df[out_df["event"] == req.success_event]
                if not matched.empty:
                    any_pending = any(
                        (not _is_settled(r["settles_on"], req.as_of)) or pd.isna(r["count"])
                        for _, r in matched.iterrows()
                    )
                    for _, orow in matched.iterrows():
                        cnt_txt = "pending" if pd.isna(orow["count"]) else str(int(orow["count"]))
                        refs.append(
                            {
                                "source_id": str(orow["report_id"]),
                                "detail": f"{orow['event']} ({orow['stage']}) count={cnt_txt} for {ad_id} in {scope_row['region']}.",
                            }
                        )
                    if any_pending:
                        outcome_status = "pending"
                        outcomes_total = None
                    else:
                        outcomes_total = int(matched["count"].sum())
                        outcome_status = "confirmed"

            # Primary metric calculation
            primary = _build_primary_metric(
                req,
                spend,
                outcomes_total,
                outcome_status,
                ad_id=ad_id,
                ad_cap=ad_cap if ad_cap is not None else scope_cap,
                structured_brief=structured_brief,
            )

            # Secondary reports
            sec_frames = [store.get_secondary_for_delivery(did, req.as_of) for did in delivery_ids]
            sec_df = pd.concat(sec_frames, ignore_index=True) if sec_frames else pd.DataFrame()

            sec_num: int | None = None
            sec_den: int | None = None
            secondary = {
                "name": req.secondary_metric,
                "value": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": req.secondary_operator,
                "limit": req.secondary_limit_pct,
                "meets_limit": None,
            }
            if not sec_df.empty:
                matched_sec = sec_df[sec_df["metric"] == req.secondary_metric]
                if not matched_sec.empty:
                    any_sec_pending = any(
                        (not _is_settled(r["settles_on"], req.as_of))
                        or pd.isna(r["numerator"])
                        or pd.isna(r["denominator"])
                        for _, r in matched_sec.iterrows()
                    )
                    for _, srow in matched_sec.iterrows():
                        if pd.isna(srow["numerator"]) or pd.isna(srow["denominator"]):
                            det = f"{req.secondary_metric} is pending (settles {srow['settles_on']})."
                        else:
                            det = (
                                f"{req.secondary_metric}: {int(srow['numerator'])} of {int(srow['denominator'])} "
                                f"over {int(srow['window_days'])} days."
                            )
                        refs.append({"source_id": str(srow["report_id"]), "detail": det})

                    if any_sec_pending:
                        secondary["status"] = "pending"
                    else:
                        sec_num = int(matched_sec["numerator"].sum())
                        sec_den = int(matched_sec["denominator"].sum())
                        if sec_den == 0:
                            secondary["status"] = "unavailable"
                        else:
                            pct = round((sec_num / sec_den) * 100.0, 2)
                            if pct == int(pct):
                                pct = int(pct)
                            secondary["value"] = pct
                            secondary["status"] = "confirmed"
                            secondary["meets_limit"] = _check_limit(
                                float(pct), req.secondary_operator, req.secondary_limit_pct
                            )

            results.append(
                AdScopeMetrics(
                    ad_id=ad_id,
                    ad_source=ad_source,
                    scope_id=scope_id,
                    eligible=eligible,
                    scope_max_spend_usd=scope_cap,
                    ad_max_spend_usd=ad_cap,
                    remaining_capacity=rem_cap,
                    limit_reason=limit_reason,
                    delivery_ids=delivery_ids,
                    spend_usd=round(spend, 2),
                    impressions=impressions,
                    clicks=clicks,
                    interactions=interactions,
                    video_starts=video_starts,
                    qualifying_outcomes=outcomes_total,
                    primary=primary,
                    secondary=secondary,
                    sec_numerator=sec_num,
                    sec_denominator=sec_den,
                    evidence_refs=refs,
                    country=str(scope_row["country"] or ""),
                    region=str(scope_row["region"] or ""),
                    audience=str(scope_row["audience"] or ""),
                    platform=str(scope_row["platform"] or ""),
                    channel=str(scope_row["channel"] or ""),
                )
            )

    return results


def _build_primary_metric(
    req: MarketingRequest,
    spend: float,
    outcomes: int | None,
    outcome_status: str,
    ad_id: str | None = None,
    ad_cap: float | None = None,
    structured_brief: "StructuredRequestBrief | None" = None,
) -> dict[str, Any]:
    obj = req.objective
    unit = "USD" if obj in ("cost_per_outcome", "net_value") else "count"
    if outcome_status == "pending":
        return {"name": obj, "value": None, "unit": unit, "status": "pending"}
    if outcome_status == "unavailable" or outcomes is None:
        return {"name": obj, "value": None, "unit": unit, "status": "unavailable"}

    if obj == "cost_per_outcome":
        if outcomes <= 0:
            return {"name": obj, "value": None, "unit": "USD", "status": "unavailable"}
        val = round(spend / outcomes, 2)
        if val == int(val):
            val = int(val)
        return {"name": obj, "value": val, "unit": "USD", "status": "confirmed"}

    if obj == "max_confirmed_outcomes":
        return {"name": obj, "value": int(outcomes), "unit": "count", "status": "confirmed"}

    if obj == "net_value":
        if req.outcome_value_usd is not None and req.incentive_cost_usd is not None:
            oval = float(req.outcome_value_usd)
            icost = float(req.incentive_cost_usd)
            val = round(outcomes * (oval - icost) - spend, 2)
            if val == int(val):
                val = int(val)
            return {"name": obj, "value": val, "unit": "USD", "status": "confirmed"}

        # Check structured brief for explicit, approved, unambiguous contribution term
        if structured_brief is not None and ad_id is not None:
            matching = [
                t
                for t in structured_brief.extracted_financial_terms
                if t.ad_id == ad_id and t.term_type == "contribution" and t.approved
            ]
            if len(matching) == 1:
                term = matching[0]
                if term.already_includes_incentives:
                    icost = 0.0
                elif req.incentive_cost_usd is not None:
                    icost = float(req.incentive_cost_usd)
                else:
                    return {"name": obj, "value": None, "unit": "USD", "status": "unavailable"}

                if structured_brief.is_reservation_projection:
                    res_price = float(ad_cap if ad_cap is not None else req.budget_usd)
                    if spend <= 0:
                        return {"name": obj, "value": None, "unit": "USD", "status": "unavailable"}
                    proj_outcomes = math.floor(res_price * (outcomes / spend))
                    val = round(proj_outcomes * (term.value_usd - icost) - res_price, 2)
                    if val == int(val):
                        val = int(val)
                    return {"name": obj, "value": val, "unit": "USD", "status": "projected"}

                val = round(outcomes * (term.value_usd - icost) - spend, 2)
                if val == int(val):
                    val = int(val)
                return {"name": obj, "value": val, "unit": "USD", "status": "confirmed"}

        return {"name": obj, "value": None, "unit": "USD", "status": "unavailable"}

    return {"name": obj, "value": None, "unit": unit, "status": "unavailable"}
