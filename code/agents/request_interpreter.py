"""Structured campaign request and financial term interpreter."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from retrieval.brief_retriever import CampaignBrief
from tools.db_tools import DatasetStore, MarketingRequest


class FinancialTerm(BaseModel):
    ad_id: str | None = None
    value_usd: float
    term_type: Literal["contribution", "revenue", "incentive_cost", "ambiguous"]
    effective_on: str | None = None
    approved: bool = True
    already_includes_incentives: bool = False
    source_id: str
    evidence_quote: str


class StructuredRequestBrief(BaseModel):
    case_id: str
    campaign_id: str
    objective: str
    primary_kpi: str
    secondary_kpi: str
    secondary_operator: str
    secondary_limit_pct: float
    budget_usd: float
    as_of: str
    decision_deadline: str
    eligible_markets: list[str] = Field(default_factory=list)
    eligible_audiences: list[str] = Field(default_factory=list)
    eligible_placements: list[str] = Field(default_factory=list)
    creative_requirements: list[str] = Field(default_factory=list)
    testing_requirements: list[str] = Field(default_factory=list)
    is_reservation_projection: bool = False
    extracted_financial_terms: list[FinancialTerm] = Field(default_factory=list)


_EFFECTIVE_DATE_RE = re.compile(r"effective\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})", re.IGNORECASE)
_SIGNED_CONTRIB_BLOCK_RE = re.compile(
    r"(?:signed\s+contribution|contribution\s+(?:terms|is))[^.]{0,180}",
    re.IGNORECASE,
)
_AD_TERM_RE = re.compile(
    r"\$\s*(\d+(?:\.\d+)?)\s*(?:per\s+qualifying\s+(?:unit|order)\s+)?(?:for\s+)?(ad_\d+)"
    r"|(ad_\d+)[^.$]{0,30}\$\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_LIMIT_CONTRIB_RE = re.compile(
    r"contribution\s+(?:is\s+)?\$\s*(\d+(?:\.\d+)?)\s*per\s+qualifying\s+(?:order|unit)",
    re.IGNORECASE,
)
_REVENUE_ONLY_RE = re.compile(
    r"\b(revenue|gross\s+sales|order\s+value)\s+(?:is|of)\s+\$\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RESERVATION_RE = re.compile(
    r"reservations?\s+are\s+full-budget\s+alternatives|project\s+whole\s+qualifying\s+outcomes",
    re.IGNORECASE,
)


def extract_financial_terms(
    req: MarketingRequest,
    store: DatasetStore,
) -> list[FinancialTerm]:
    """Extract explicit, approved financial terms without conflating revenue with contribution."""
    terms: list[FinancialTerm] = []
    q = req.question

    # 1. Check for revenue-only mentions (must NOT be used as net contribution)
    for m in _REVENUE_ONLY_RE.finditer(q):
        terms.append(
            FinancialTerm(
                ad_id=None,
                value_usd=float(m.group(2)),
                term_type="revenue",
                approved=False,
                source_id=req.case_id,
                evidence_quote=m.group(0).strip(),
            )
        )

    # 2. Check signed contribution terms in request question (e.g., case_36, case_44)
    if "signed contribution" in q.lower():
        eff_m = _EFFECTIVE_DATE_RE.search(q)
        eff_date = eff_m.group(1) if eff_m else None
        is_effective = (eff_date is None) or (eff_date <= req.as_of)
        includes_inc = "already reflect returns and offer credits" in q.lower()
        for m in _AD_TERM_RE.finditer(q):
            val = float(m.group(1) or m.group(4))
            aid = str(m.group(2) or m.group(3))
            terms.append(
                FinancialTerm(
                    ad_id=aid,
                    value_usd=val,
                    term_type="contribution",
                    effective_on=eff_date,
                    approved=is_effective,
                    already_includes_incentives=includes_inc,
                    source_id=req.case_id,
                    evidence_quote=m.group(0).strip(),
                )
            )

    # 3. Check signed account finance terms in ad_limits (e.g., case_59, case_145)
    scopes_df = store.get_case_scopes(req.case_id)
    for _, srow in scopes_df.iterrows():
        sid = str(srow["scope_id"])
        lims = store.ad_limits[
            (store.ad_limits["scope_id"] == sid)
            & (store.ad_limits["reported_on"] <= req.as_of)
            & (store.ad_limits["effective_on"] <= req.as_of)
        ]
        for _, lrow in lims.iterrows():
            reason = str(lrow["reason"] or "")
            if not reason:
                continue
            r_low = reason.lower()
            # Reject unapproved / next-cycle revisions
            if "not approved" in r_low or "next-cycle" in r_low:
                continue
            if "signed account finance terms" in r_low:
                cm = _LIMIT_CONTRIB_RE.search(reason)
                if cm:
                    terms.append(
                        FinancialTerm(
                            ad_id=str(lrow["ad_id"]),
                            value_usd=float(cm.group(1)),
                            term_type="contribution",
                            effective_on=str(lrow["effective_on"]),
                            approved=True,
                            already_includes_incentives=("before the per-order incentive" not in r_low),
                            source_id=str(lrow["limit_id"]),
                            evidence_quote=reason[:160],
                        )
                    )

    return terms


def interpret_request(
    req: MarketingRequest,
    brief: CampaignBrief | None,
    store: DatasetStore,
) -> StructuredRequestBrief:
    """Build a validated structured interpretation of the request, brief, and scopes."""
    scopes_df = store.get_case_scopes(req.case_id)
    elig = scopes_df[scopes_df["eligible"] == 1]

    markets = sorted({str(x) for x in elig["region"].dropna().tolist() if str(x).strip()})
    audiences = sorted({str(x) for x in elig["audience"].dropna().tolist() if str(x).strip()})
    placements = sorted({str(x) for x in elig["channel"].dropna().tolist() if str(x).strip()})

    creative_reqs: list[str] = []
    if re.search(r"\b(creative|opening|timestamp|video|copy|cta|image|cut|hook)\b", req.question, re.I):
        creative_reqs.append("creative_or_timestamp_review_requested")

    testing_reqs: list[str] = []
    if re.search(r"\b(propose|test|experiment|a/b|comparison)\b", req.question, re.I):
        testing_reqs.append("ab_comparison_or_test_design_requested")

    is_res_proj = bool(_RESERVATION_RE.search(req.question))
    fin_terms = extract_financial_terms(req, store)

    return StructuredRequestBrief(
        case_id=req.case_id,
        campaign_id=req.campaign_id,
        objective=req.objective,
        primary_kpi=brief.primary_metric if brief and brief.primary_metric else req.success_event,
        secondary_kpi=req.secondary_metric,
        secondary_operator=req.secondary_operator,
        secondary_limit_pct=req.secondary_limit_pct,
        budget_usd=req.budget_usd,
        as_of=req.as_of,
        decision_deadline=req.decision_deadline,
        eligible_markets=markets,
        eligible_audiences=audiences,
        eligible_placements=placements,
        creative_requirements=creative_reqs,
        testing_requirements=testing_reqs,
        is_reservation_projection=is_res_proj,
        extracted_financial_terms=fin_terms,
    )
