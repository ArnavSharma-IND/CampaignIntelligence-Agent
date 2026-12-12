"""Cached SQLite & CSV data access layer with strict temporal cutoff enforcement."""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class MarketingRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


def _opt_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    return float(s)


def load_requests(csv_path: Path) -> list[MarketingRequest]:
    requests: list[MarketingRequest] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            requests.append(
                MarketingRequest(
                    case_id=row["case_id"].strip(),
                    campaign_id=row["campaign_id"].strip(),
                    question=row["question"].strip(),
                    as_of=row["as_of"].strip(),
                    decision_deadline=row["decision_deadline"].strip(),
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"].strip(),
                    success_event=row["success_event"].strip(),
                    outcome_value_usd=_opt_float(row.get("outcome_value_usd")),
                    incentive_cost_usd=_opt_float(row.get("incentive_cost_usd")),
                    secondary_metric=row["secondary_metric"].strip(),
                    secondary_operator=row["secondary_operator"].strip(),
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
            )
    return requests


class DatasetStore:
    """In-memory indexed store over all 8 SQLite databases for fast, deterministic queries."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.ads = self._read_table("ads.sqlite", "ads")
        self.case_scopes = self._read_table("case_scopes.sqlite", "case_scopes")
        self.ad_limits = self._read_table("ad_limits.sqlite", "ad_limits")
        self.delivery_report = self._read_table("delivery_report.sqlite", "delivery_report")
        self.outcome_reports = self._read_table("outcome_reports.sqlite", "outcome_reports")
        self.secondary_reports = self._read_table("secondary_reports.sqlite", "secondary_reports")
        self.ab_tests = self._read_table("ab_tests.sqlite", "ab_tests")
        self.video_segment_metrics = self._read_table(
            "video_segment_metrics.sqlite", "video_segment_metrics"
        )

        # Pre-index lookups for O(1) slice access
        self._ads_by_id = self.ads.set_index("ad_id", drop=False).to_dict("index")
        self._scopes_by_case = {
            cid: df.copy() for cid, df in self.case_scopes.groupby("case_id", sort=False)
        }
        self._deliveries_by_scope = {
            sid: df.copy() for sid, df in self.delivery_report.groupby("scope_id", sort=False)
        }
        self._outcomes_by_delivery = {
            did: df.copy() for did, df in self.outcome_reports.groupby("delivery_id", sort=False)
        }
        self._secondary_by_delivery = {
            did: df.copy() for did, df in self.secondary_reports.groupby("delivery_id", sort=False)
        }
        self._limits_by_scope = {
            sid: df.copy() for sid, df in self.ad_limits.groupby("scope_id", sort=False)
        }
        self._video_by_delivery = {
            did: df.copy() for did, df in self.video_segment_metrics.groupby("delivery_id", sort=False)
        }
        self._ab_by_delivery = {
            did: df.copy() for did, df in self.ab_tests.groupby("delivery_id", sort=False)
        }

    def _read_table(self, db_name: str, table_name: str) -> pd.DataFrame:
        conn = sqlite3.connect(self.dataset_dir / db_name)
        try:
            return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        finally:
            conn.close()

    def get_case_scopes(self, case_id: str) -> pd.DataFrame:
        return self._scopes_by_case.get(case_id, self.case_scopes.iloc[0:0]).copy()

    def get_campaign_ads(self, campaign_id: str) -> pd.DataFrame:
        return self.ads[self.ads["campaign_id"] == campaign_id].copy()

    def get_ad(self, ad_id: str) -> dict[str, Any] | None:
        return self._ads_by_id.get(ad_id)

    def get_deliveries_for_scope(self, scope_id: str, as_of: str) -> pd.DataFrame:
        df = self._deliveries_by_scope.get(scope_id)
        if df is None or df.empty:
            return self.delivery_report.iloc[0:0].copy()
        return df[df["delivery_date"] <= as_of].copy()

    def get_outcomes_for_delivery(self, delivery_id: str, as_of: str) -> pd.DataFrame:
        df = self._outcomes_by_delivery.get(delivery_id)
        if df is None or df.empty:
            return self.outcome_reports.iloc[0:0].copy()
        return df[df["reported_on"] <= as_of].copy()

    def get_secondary_for_delivery(self, delivery_id: str, as_of: str) -> pd.DataFrame:
        df = self._secondary_by_delivery.get(delivery_id)
        if df is None or df.empty:
            return self.secondary_reports.iloc[0:0].copy()
        return df[df["reported_on"] <= as_of].copy()

    def get_ad_limits(self, scope_id: str, ad_id: str, as_of: str) -> pd.DataFrame:
        df = self._limits_by_scope.get(scope_id)
        if df is None or df.empty:
            return self.ad_limits.iloc[0:0].copy()
        sub = df[(df["ad_id"] == ad_id) & (df["reported_on"] <= as_of) & (df["effective_on"] <= as_of)]
        return sub.sort_values("effective_on")

    def get_video_segments(self, delivery_id: str, as_of: str) -> pd.DataFrame:
        df = self._video_by_delivery.get(delivery_id)
        if df is None or df.empty:
            return self.video_segment_metrics.iloc[0:0].copy()
        return df[df["reported_on"] <= as_of].sort_values("segment_start_ms")

    def get_ab_tests_for_deliveries(self, delivery_ids: list[str], as_of: str) -> pd.DataFrame:
        if not delivery_ids:
            return self.ab_tests.iloc[0:0].copy()
        sub = self.ab_tests[
            (self.ab_tests["delivery_id"].isin(delivery_ids))
            & (self.ab_tests["reported_on"] <= as_of)
        ]
        if sub.empty:
            return sub
        comp_ids = sub["comparison_id"].unique().tolist()
        return self.ab_tests[
            (self.ab_tests["comparison_id"].isin(comp_ids))
            & (self.ab_tests["reported_on"] <= as_of)
        ].copy()
