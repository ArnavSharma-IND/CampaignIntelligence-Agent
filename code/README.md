# Orchestrate December 2026 — Campaign Intelligence & Budget Optimization Agent

## Architecture

The solution in `code/` implements a modular, evidence-grounded multi-agent pipeline:

- **`tools/db_tools.py`**: Indexed in-memory store over all 8 SQLite databases (`ads`, `case_scopes`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`) enforcing `delivery_date <= as_of` and `reported_on <= as_of`.
- **`retrieval/brief_retriever.py`**: Loads and indexes all 30 campaign briefs in `dataset/campaign_briefs/`.
- **`analytics/metrics_engine.py`**: Reconstructs spend, impressions, clicks, qualifying outcomes, primary metrics (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`), and secondary metric rates from raw numerators/denominators, preserving `confirmed`, `pending`, `unavailable`, and measured `0` states.
- **`analytics/experiment_analyzer.py`**: Pools multi-delivery A/B arms from `ab_tests.sqlite` at `as_of`, evaluates primary/secondary compliance, and proposes follow-up tests with cost and deadline feasibility checks when requested or when evidence is pending.
- **`multimodal/creative_inspector.py`**: Inspects ad copy, CTAs, image dimensions/brightness (`PIL`), video duration/resolution (`OpenCV`), and `video_segment_metrics` timestamps with local media caching.
- **`optimization/budget_optimizer.py`**: Constrained allocator maximizing the client's objective across eligible `campaign` ads while enforcing `scope.max_spend_usd`, `ad_limits.max_spend_usd`, `remaining_capacity`, and `secondary.meets_limit == True`, leaving unsupported budget in `unallocated_budget_usd`.
- **`agents/orchestrator.py` & `agents/llm_client.py`**: Coordinates the specialist modules, generates grounded plans + rationales (using OpenAI/Gemini when `USE_LLM=true` and API keys are set in `.env`, or deterministic grounded synthesis when running offline), and logs structured traces to `code/traces/scored_traces.jsonl`.
- **`evaluation/evaluator.py`**: Independent evaluator checking data retrieval, metric reconstruction, eligibility, spend caps, secondary limits, budget reconciliation, and JSON schema across all 500 scored cases, generating `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup & Reproduction

```bash
pip install -r code/requirements.txt
python code/main.py
```

This generates:
- `output.csv` at the repository root (500 scored plans)
- `code/evaluation/evaluation.md` (500 independent per-case verdicts)
- `code/evaluation/usage_report.md` (token & cost breakdown)
- `code/traces/scored_traces.jsonl` (per-case execution traces)

Run tests and sample validation:
```bash
pytest code/tests/
python code/main.py --sample
```

## Determinism & Reproducibility

With `USE_LLM=false` (default), all calculations, tie-breakers, and outputs are 100% deterministic (`random_seed=42`, zero API cost). When `USE_LLM=true` with `OPENAI_API_KEY` or `GEMINI_API_KEY` set in `.env`, `temperature=0.0` is used for rationale synthesis while all metrics, eligibility, and budget allocations remain deterministically computed.
