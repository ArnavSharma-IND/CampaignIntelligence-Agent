"""Unified LLM & VLM client with retries, timeouts, JSON validation, and cost tracking."""

from __future__ import annotations

import base64
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from config import LLMConfig

T = TypeVar("T", bound=BaseModel)

# Approximate USD per 1M tokens for common models
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
}

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


@dataclass
class ModelUsageStats:
    provider: str
    model: str
    calls: int = 0
    failed_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(self.model, (0.15, 0.60))
        return (self.input_tokens * in_rate + self.output_tokens * out_rate) / 1_000_000.0


@dataclass
class UsageTracker:
    by_model: dict[tuple[str, str], ModelUsageStats] = field(default_factory=dict)

    def record(self, provider: str, model: str, in_tok: int, out_tok: int) -> None:
        key = (provider, model)
        if key not in self.by_model:
            self.by_model[key] = ModelUsageStats(provider=provider, model=model)
        st = self.by_model[key]
        st.calls += 1
        st.input_tokens += in_tok
        st.output_tokens += out_tok

    def record_failure(self, provider: str, model: str) -> None:
        key = (provider, model)
        if key not in self.by_model:
            self.by_model[key] = ModelUsageStats(provider=provider, model=model)
        self.by_model[key].failed_calls += 1


class LLMClient:
    """Optional LLM/VLM reasoning client; falls back cleanly when disabled or unconfigured."""

    def __init__(self, cfg: LLMConfig, client_override: Any = None) -> None:
        self.cfg = cfg
        self.usage = UsageTracker()
        self._client: Any = client_override
        self.active_provider = "local-deterministic"
        self.active_model = "analytical-engine"

        if client_override is not None:
            self.active_provider = cfg.provider
            self.active_model = cfg.model
        elif cfg.use_llm and cfg.provider == "openai" and cfg.openai_api_key:
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=cfg.openai_api_key, timeout=cfg.timeout_sec)
                self.active_provider = "openai"
                self.active_model = cfg.model
            except Exception:
                self._client = None
        elif cfg.use_llm and cfg.provider == "gemini" and cfg.gemini_api_key:
            try:
                from google import genai

                self._client = genai.Client(api_key=cfg.gemini_api_key)
                self.active_provider = "gemini"
                self.active_model = cfg.model
            except Exception:
                self._client = None

    @property
    def is_llm_active(self) -> bool:
        return self._client is not None

    @property
    def is_vlm_active(self) -> bool:
        return self._client is not None

    def _with_retries(self, fn: Callable[[], str | None]) -> str | None:
        attempts = max(1, int(self.cfg.max_retries) + 1)
        for attempt in range(attempts):
            try:
                res = fn()
                if res is not None:
                    return res
            except Exception:
                self.usage.record_failure(self.active_provider, self.active_model)
            if attempt + 1 < attempts and self.cfg.retry_backoff_sec > 0:
                time.sleep(self.cfg.retry_backoff_sec * (2**attempt))
        return None

    def generate_text(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self.is_llm_active:
            return None

        def _call() -> str | None:
            if self.active_provider == "openai":
                resp = self._client.chat.completions.create(
                    model=self.active_model,
                    temperature=self.cfg.temperature,
                    max_tokens=self.cfg.max_tokens,
                    timeout=self.cfg.timeout_sec,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                u = resp.usage
                if u:
                    self.usage.record(
                        "openai",
                        self.active_model,
                        int(u.prompt_tokens or 0),
                        int(u.completion_tokens or 0),
                    )
                return (resp.choices[0].message.content or "").strip()

            if self.active_provider == "gemini":
                resp = self._client.models.generate_content(
                    model=self.active_model,
                    contents=f"{system_prompt}\n\n{user_prompt}",
                )
                um = getattr(resp, "usage_metadata", None)
                in_t = int(getattr(um, "prompt_token_count", 0) or 0) if um else 0
                out_t = int(getattr(um, "candidates_token_count", 0) or 0) if um else 0
                self.usage.record("gemini", self.active_model, in_t, out_t)
                return (resp.text or "").strip()
            return None

        return self._with_retries(_call)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: type[T],
    ) -> T | None:
        raw = self.generate_text(system_prompt, user_prompt)
        if not raw:
            return None
        return self._parse_and_validate(raw, schema_model)

    def analyze_images_vlm(
        self,
        image_bytes_list: list[bytes],
        prompt: str,
        schema_model: type[T],
    ) -> T | None:
        """Analyze one or more JPEG image/keyframe byte buffers via VLM."""
        if not self.is_vlm_active or not image_bytes_list:
            return None

        def _call() -> str | None:
            if self.active_provider == "openai":
                content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
                for img_b in image_bytes_list:
                    b64 = base64.b64encode(img_b).decode("ascii")
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        }
                    )
                resp = self._client.chat.completions.create(
                    model=self.active_model,
                    temperature=self.cfg.temperature,
                    max_tokens=self.cfg.max_tokens,
                    timeout=self.cfg.timeout_sec,
                    messages=[{"role": "user", "content": content}],
                )
                u = resp.usage
                if u:
                    self.usage.record(
                        "openai",
                        self.active_model,
                        int(u.prompt_tokens or 0),
                        int(u.completion_tokens or 0),
                    )
                return (resp.choices[0].message.content or "").strip()

            if self.active_provider == "gemini":
                from google.genai import types

                parts: list[Any] = [prompt]
                for img_b in image_bytes_list:
                    parts.append(types.Part.from_bytes(data=img_b, mime_type="image/jpeg"))
                resp = self._client.models.generate_content(
                    model=self.active_model,
                    contents=parts,
                )
                um = getattr(resp, "usage_metadata", None)
                in_t = int(getattr(um, "prompt_token_count", 0) or 0) if um else 0
                out_t = int(getattr(um, "candidates_token_count", 0) or 0) if um else 0
                self.usage.record("gemini", self.active_model, in_t, out_t)
                return (resp.text or "").strip()
            return None

        raw = self._with_retries(_call)
        if not raw:
            return None
        return self._parse_and_validate(raw, schema_model)

    @staticmethod
    def _parse_and_validate(raw: str, schema_model: type[T]) -> T | None:
        m = _JSON_FENCE_RE.search(raw)
        candidate = m.group(1) if m else raw
        try:
            data = json.loads(candidate)
            return schema_model.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            return None
