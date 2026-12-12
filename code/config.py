"""Configuration for Orchestrate December 2026 Campaign Intelligence Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent

load_dotenv(CODE_DIR / ".env")
load_dotenv(REPO_ROOT / ".env")


@dataclass(frozen=True)
class PathsConfig:
    repo_root: Path = REPO_ROOT
    code_dir: Path = CODE_DIR
    dataset_dir: Path = REPO_ROOT / "dataset"
    briefs_dir: Path = REPO_ROOT / "dataset" / "campaign_briefs"
    media_dir: Path = REPO_ROOT / "dataset" / "media"
    requests_csv: Path = REPO_ROOT / "dataset" / "marketing_requests.csv"
    sample_requests_csv: Path = REPO_ROOT / "dataset" / "sample_marketing_requests.csv"
    sample_output_csv: Path = REPO_ROOT / "dataset" / "sample_output.csv"
    output_csv: Path = REPO_ROOT / "output.csv"
    eval_dir: Path = CODE_DIR / "evaluation"
    traces_dir: Path = CODE_DIR / "traces"


@dataclass(frozen=True)
class LLMConfig:
    use_llm: bool = field(
        default_factory=lambda: os.environ.get("USE_LLM", "false").lower() == "true"
    )
    provider: str = field(default_factory=lambda: os.environ.get("LLM_PROVIDER", "openai"))
    model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "gpt-4o-mini"))
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", ""))
    temperature: float = 0.0
    max_tokens: int = 500
    timeout_sec: float = 30.0
    max_retries: int = 2
    retry_backoff_sec: float = 0.5


@dataclass(frozen=True)
class AppConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    random_seed: int = 42
