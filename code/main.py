"""CLI entry point for the Orchestrate December 2026 Campaign Intelligence Agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agents.llm_client import LLMClient
from agents.orchestrator import CampaignOrchestrator
from config import AppConfig
from evaluation.evaluator import (
    REQUIRED_COLUMNS,
    evaluate_predictions,
    write_evaluation_md,
    write_usage_report_md,
)
from multimodal.creative_inspector import CreativeInspector
from retrieval.brief_retriever import BriefRetriever
from tools.db_tools import DatasetStore, load_requests


def write_output_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_traces_jsonl(traces: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for tr in traces:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Orchestrate December 2026 — Campaign Intelligence & Budget Optimization Agent"
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on sample_marketing_requests.csv instead of the 500 scored requests",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override output CSV path",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of requests to process",
    )
    args = parser.parse_args()

    cfg = AppConfig()
    req_path = cfg.paths.sample_requests_csv if args.sample else cfg.paths.requests_csv
    out_path = args.output or (
        cfg.paths.code_dir / "sample_pred.csv" if args.sample else cfg.paths.output_csv
    )

    print(f"Loading dataset from {cfg.paths.dataset_dir}...")
    store = DatasetStore(cfg.paths.dataset_dir)
    briefs = BriefRetriever(cfg.paths.briefs_dir)
    llm = LLMClient(cfg.llm)
    creative = CreativeInspector(cfg.paths.dataset_dir, llm=llm)
    orchestrator = CampaignOrchestrator(cfg, store, briefs, creative, llm)

    requests = load_requests(req_path)
    if args.limit:
        requests = requests[: args.limit]
    print(f"Processing {len(requests)} requests from {req_path.name} (mode={llm.active_provider})...")

    rows: list[dict] = []
    traces: list[dict] = []
    for req in requests:
        res = orchestrator.run_case(req)
        rows.append(res.row)
        traces.append(res.trace)

    write_output_csv(rows, out_path)
    print(f"Wrote {len(rows)} plans to {out_path}")

    if not args.sample:
        write_traces_jsonl(traces, cfg.paths.traces_dir / "scored_traces.jsonl")
        traces_by_case = {t["case_id"]: t for t in traces}
        verdicts, summary = evaluate_predictions(requests, out_path, store, traces_by_case=traces_by_case)
        write_evaluation_md(verdicts, summary, cfg.paths.eval_dir / "evaluation.md", output_csv_path=out_path)
        write_usage_report_md(llm.usage, len(requests), cfg.paths.eval_dir / "usage_report.md", traces=traces)
        print(
            f"Evaluation complete: PASS={summary['PASS']} WARN={summary['WARN']} FAIL={summary['FAIL']}"
        )
    else:
        traces_by_case = {t["case_id"]: t for t in traces}
        verdicts, summary = evaluate_predictions(requests, out_path, store, traces_by_case=traces_by_case)
        print(
            f"Sample evaluation: PASS={summary['PASS']} WARN={summary['WARN']} FAIL={summary['FAIL']}"
        )


if __name__ == "__main__":
    main()
