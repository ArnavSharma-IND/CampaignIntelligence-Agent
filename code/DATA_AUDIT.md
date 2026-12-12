# Dataset Forensics & Audit (`DATA_AUDIT.md`)

## 1. Repository & Dataset Inventory

| Artifact | Path | Count / Size | Purpose |
| --- | --- | --- | --- |
| Scored Requests | `dataset/marketing_requests.csv` | 500 rows | Scored client budget allocation requests (`as_of` from `2026-01-13` to `2026-12-20`) |
| Sample Requests | `dataset/sample_marketing_requests.csv` | 37 rows | Development & validation requests (0 overlap with scored `case_id`s) |
| Sample Outputs | `dataset/sample_output.csv` | 37 rows | Worked reference plans matched by `case_id` |
| Output Template | `dataset/output.csv` | 0 data rows | Exact required header schema |
| Campaign Briefs | `dataset/campaign_briefs/*.md` | 30 files | Goals, target audience, qualifying outcomes, budgets, deadlines |
| Ad Catalog | `dataset/ads.sqlite` (`ads`) | 221 rows | Client (`campaign`) and peer (`peer`) ad copy, CTA, media path |
| Case Scopes | `dataset/case_scopes.sqlite` (`case_scopes`) | 1,239 rows | Markets, audiences, platforms, channels, devices, eligibility (`0`/`1`), `max_spend_usd` |
| Ad Limits | `dataset/ad_limits.sqlite` (`ad_limits`) | 792 rows | Ad-specific `max_spend_usd`, `remaining_capacity`, `effective_on`, `reported_on`, `reason` |
| Delivery Reports | `dataset/delivery_report.sqlite` (`delivery_report`) | 2,155 rows | `delivery_id`, `scope_id`, `ad_id`, `delivery_date`, impressions, clicks, interactions, video_starts, `spend_usd` |
| Outcome Reports | `dataset/outcome_reports.sqlite` (`outcome_reports`) | 4,571 rows | Funnel & outcome `count` by `delivery_id`, `event`, `stage`, `reported_on`, `settles_on` |
| Secondary Reports | `dataset/secondary_reports.sqlite` (`secondary_reports`) | 2,193 rows | `metric`, `numerator`, `denominator`, `window_days`, `reported_on`, `settles_on` |
| A/B Tests | `dataset/ab_tests.sqlite` (`ab_tests`) | 210 rows | `comparison_id`, `arm_id`, `delivery_id`, `assignment_method`, `changed_element`, `held_fixed`, `reported_on` |
| Video Segment Metrics | `dataset/video_segment_metrics.sqlite` (`video_segment_metrics`) | 594 rows | `segment_start_ms`, `segment_end_ms`, `playbacks_at_start`, `playbacks_at_end`, `cta_clicks`, `reported_on` |
| Media Assets | `dataset/media/<brand>/` | 88 files | 60 `.jpg` images + 28 `.mp4` videos |

## 2. CSV Schemas

### Input (`marketing_requests.csv`, `sample_marketing_requests.csv`)
`case_id, campaign_id, question, as_of, decision_deadline, budget_usd, objective, success_event, outcome_value_usd, incentive_cost_usd, secondary_metric, secondary_operator, secondary_limit_pct`

- **Objectives**: `cost_per_outcome`, `max_confirmed_outcomes`, `net_value`
- **Secondary operators**: `<=`, `>=`

### Output (`output.csv`, `sample_output.csv`)
`case_id, allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, evidence_refs_json, rationale`

## 3. Relational Schema & Cutoff Rules

```text
marketing_requests (case_id, campaign_id, as_of)
  ├── campaign_briefs/*.md (campaign_id)
  ├── case_scopes (case_id -> scope_id, eligible, max_spend_usd)
  │     ├── ad_limits (scope_id, ad_id -> max_spend_usd, remaining_capacity, reported_on <= as_of)
  │     └── delivery_report (scope_id, ad_id -> delivery_id, delivery_date <= as_of, spend_usd, impressions, clicks)
  │           ├── outcome_reports (delivery_id, event, stage, count, reported_on <= as_of, settles_on)
  │           ├── secondary_reports (delivery_id, metric, numerator, denominator, reported_on <= as_of, settles_on)
  │           ├── ab_tests (delivery_id -> comparison_id, arm_id, reported_on <= as_of)
  │           └── video_segment_metrics (delivery_id -> segment_start_ms, segment_end_ms, cta_clicks, reported_on <= as_of)
  └── ads (ad_id, campaign_id, ad_source, media_path, ad_copy, cta)
```

### Temporal & Status Rules
- **Cutoff**: Only records with `delivery_date <= as_of` and `reported_on <= as_of` are visible at decision time.
- **Pending**: If `settles_on` is non-null and `settles_on > as_of` (or `count` / `numerator` is `None`), status is `"pending"` and value is `null`.
- **Unavailable**: If report is missing or `denominator == 0` or `outcomes == 0` for `cost_per_outcome`, status is `"unavailable"` and value is `null`.
- **Measured zero**: When `count == 0` or `numerator == 0` with `denominator > 0` and settled by `as_of`, emit numeric `0` (not `null`).
- **Rate aggregation**: Always sum `numerator` and `denominator` across pooled deliveries before dividing; never average percentages.
