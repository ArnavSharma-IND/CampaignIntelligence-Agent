"""Multimodal creative asset, keyframe, copy, and video segment inspector."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
from PIL import Image, ImageStat
from pydantic import BaseModel, Field

from analytics.metrics_engine import AdScopeMetrics
from prompts.system_prompts import VLM_CREATIVE_PROMPT
from tools.db_tools import DatasetStore, MarketingRequest

if TYPE_CHECKING:
    from agents.llm_client import LLMClient


class VLMCreativeObservation(BaseModel):
    observed_subjects: list[str] = Field(default_factory=list)
    legible_text: list[str] = Field(default_factory=list)
    visual_hierarchy: str = ""
    objective_alignment: str = ""
    proposed_improvement: str = ""
    element: str = "visual creative"


@dataclass
class CreativeInsight:
    recommendations: list[dict[str, Any]] = field(default_factory=list)
    evidence_refs: list[dict[str, str]] = field(default_factory=list)
    inspection_mode: str = "metadata_and_copy_only"


def _fmt_ms(ms: int) -> str:
    sec = max(0, int(round(ms / 1000.0)))
    m, s = divmod(sec, 60)
    return f"{m:02d}:{s:02d}"


class CreativeInspector:
    """Inspects ad copy, CTA, image properties, video keyframes, and segment engagement."""

    def __init__(self, dataset_dir: Path, llm: "LLMClient | None" = None) -> None:
        self.dataset_dir = dataset_dir
        self.llm = llm
        self._media_cache: dict[str, dict[str, Any]] = {}
        self._keyframe_cache: dict[tuple[str, tuple[int, ...]], list[bytes]] = {}
        self._vlm_cache: dict[str, VLMCreativeObservation | None] = {}

    def inspect_media(self, media_path: str | None) -> dict[str, Any]:
        if not media_path:
            return {}
        if media_path in self._media_cache:
            return self._media_cache[media_path]

        full_path = self.dataset_dir / media_path
        if not full_path.exists():
            info = {"exists": False, "path": media_path}
            self._media_cache[media_path] = info
            return info

        ext = full_path.suffix.lower()
        info: dict[str, Any] = {"exists": True, "path": media_path, "type": ext}
        try:
            if ext in (".jpg", ".jpeg", ".png", ".webp"):
                with Image.open(full_path) as img:
                    w, h = img.size
                    stat = ImageStat.Stat(img.convert("L"))
                    info.update(
                        {
                            "media_kind": "image",
                            "width": w,
                            "height": h,
                            "aspect_ratio": round(w / max(1, h), 2),
                            "mean_brightness": round(stat.mean[0], 1),
                        }
                    )
            elif ext in (".mp4", ".mov", ".webm"):
                cap = cv2.VideoCapture(str(full_path))
                if cap.isOpened():
                    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    dur_ms = int((frames / fps) * 1000) if fps > 0 else 0
                    info.update(
                        {
                            "media_kind": "video",
                            "width": w,
                            "height": h,
                            "fps": round(fps, 1),
                            "duration_ms": dur_ms,
                        }
                    )
                cap.release()
        except Exception as exc:
            info["error"] = str(exc)

        self._media_cache[media_path] = info
        return info

    def extract_keyframes(
        self,
        media_path: str | None,
        timestamps_ms: tuple[int, ...] = (0, 3000),
    ) -> list[bytes]:
        """Extract JPEG-encoded frames for an image or at specified video timestamps."""
        if not media_path:
            return []
        key = (media_path, timestamps_ms)
        if key in self._keyframe_cache:
            return self._keyframe_cache[key]

        full_path = self.dataset_dir / media_path
        if not full_path.exists():
            return []

        frames_bytes: list[bytes] = []
        ext = full_path.suffix.lower()
        try:
            if ext in (".jpg", ".jpeg", ".png", ".webp"):
                with Image.open(full_path) as img:
                    buf = io.BytesIO()
                    img.convert("RGB").save(buf, format="JPEG", quality=85)
                    frames_bytes.append(buf.getvalue())
            elif ext in (".mp4", ".mov", ".webm"):
                cap = cv2.VideoCapture(str(full_path))
                if cap.isOpened():
                    for ts in timestamps_ms:
                        cap.set(cv2.CAP_PROP_POS_MSEC, float(ts))
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            ok_enc, enc = cv2.imencode(".jpg", frame)
                            if ok_enc:
                                frames_bytes.append(enc.tobytes())
                cap.release()
        except Exception:
            frames_bytes = []

        self._keyframe_cache[key] = frames_bytes
        return frames_bytes

    def _run_vlm_if_available(
        self,
        ad_id: str,
        media_path: str | None,
        ad_copy: str,
        cta: str,
        objective: str,
        timestamps_ms: tuple[int, ...] = (0, 3000),
    ) -> VLMCreativeObservation | None:
        if self.llm is None or not self.llm.is_vlm_active or not media_path:
            return None
        cache_key = f"{ad_id}:{media_path}"
        if cache_key in self._vlm_cache:
            return self._vlm_cache[cache_key]

        frames = self.extract_keyframes(media_path, timestamps_ms=timestamps_ms)
        if not frames:
            self._vlm_cache[cache_key] = None
            return None

        prompt = (
            f"{VLM_CREATIVE_PROMPT}\n"
            f"Campaign objective: {objective}\n"
            f"Ad copy: {ad_copy}\n"
            f"CTA: {cta}\n"
        )
        obs = self.llm.analyze_images_vlm(frames, prompt, VLMCreativeObservation)
        self._vlm_cache[cache_key] = obs
        return obs

    def analyze_case_creatives(
        self,
        req: MarketingRequest,
        store: DatasetStore,
        case_metrics: list[AdScopeMetrics],
    ) -> CreativeInsight:
        recs: list[dict[str, Any]] = []
        refs: list[dict[str, str]] = []
        seen_recs: set[tuple[str | None, str]] = set()
        used_vlm = False

        asks_creative = bool(
            re.search(
                r"\b(creative|opening|timestamp|video|copy|cta|image|cut|new ad|brief|hook|test)\b",
                req.question,
                re.IGNORECASE,
            )
        )

        # 1. Inspect video segment metrics (and VLM keyframes if active)
        for m in case_metrics:
            ad = store.get_ad(m.ad_id) or {}
            media_path = ad.get("media_path")
            ad_copy = str(ad.get("ad_copy") or "")
            cta = str(ad.get("cta") or "")
            for did in m.delivery_ids:
                seg_df = store.get_video_segments(did, req.as_of)
                if seg_df.empty:
                    continue

                media_info = self.inspect_media(media_path)
                opening = seg_df.iloc[0]
                best_cta_row = seg_df.loc[seg_df["cta_clicks"].idxmax()]

                open_start = int(opening["segment_start_ms"])
                open_end = int(opening["segment_end_ms"])
                best_start = int(best_cta_row["segment_start_ms"])
                best_end = int(best_cta_row["segment_end_ms"])

                open_clicks = int(opening["cta_clicks"])
                best_clicks = int(best_cta_row["cta_clicks"])
                open_drop = (
                    (int(opening["playbacks_at_start"]) - int(opening["playbacks_at_end"]))
                    / max(1, int(opening["playbacks_at_start"]))
                )

                if best_start > open_start and best_clicks > open_clicks:
                    ts_range = f"{_fmt_ms(best_start)}–{_fmt_ms(best_end)}"
                    key = (m.ad_id, "video opening")
                    if key not in seen_recs:
                        seen_recs.add(key)
                        vlm_obs = self._run_vlm_if_available(
                            m.ad_id,
                            media_path,
                            ad_copy,
                            cta,
                            req.objective,
                            timestamps_ms=(open_start, best_start),
                        )
                        if vlm_obs and vlm_obs.observed_subjects:
                            used_vlm = True
                            vis_note = f" Visuals observed: {', '.join(vlm_obs.observed_subjects[:3])}."
                        else:
                            vis_note = ""

                        recs.append(
                            {
                                "ad_variant_id": m.ad_id,
                                "element": "video opening",
                                "proposed_change": (
                                    f"Test an opening cut that leads with the {ts_range} segment "
                                    f"({best_clicks} CTA clicks vs {open_clicks} in {_fmt_ms(open_start)}–{_fmt_ms(open_end)}; "
                                    f"opening drop-off {open_drop:.0%}).{vis_note}"
                                ),
                                "reference": ts_range,
                            }
                        )
                        dur_note = (
                            f" ({media_info.get('duration_ms', 0)/1000:.1f}s {media_info.get('width', '')}x{media_info.get('height', '')})"
                            if media_info.get("media_kind") == "video"
                            else ""
                        )
                        refs.append(
                            {
                                "source_id": str(best_cta_row["segment_report_id"]),
                                "detail": (
                                    f"{m.ad_id} ({did}{dur_note}) peak CTA window {ts_range} had {best_clicks} CTA clicks "
                                    f"({int(best_cta_row['playbacks_at_start'])}->{int(best_cta_row['playbacks_at_end'])} playbacks)."
                                ),
                            }
                        )

        # 2. If request explicitly asks for creative/new creative ideas and no video rec was added
        if asks_creative and not recs:
            camp_ads = store.get_campaign_ads(req.campaign_id)
            camp_only = camp_ads[camp_ads["ad_source"] == "campaign"]
            if not camp_only.empty:
                top_ad = camp_only.iloc[0]
                media_path = top_ad.get("media_path")
                media_info = self.inspect_media(media_path)
                ad_id = str(top_ad["ad_id"])
                cta = str(top_ad.get("cta") or "Learn More")
                copy_snippet = str(top_ad.get("ad_copy") or "").strip()[:90]

                vlm_obs = self._run_vlm_if_available(
                    ad_id,
                    media_path,
                    copy_snippet,
                    cta,
                    req.objective,
                )
                if vlm_obs and vlm_obs.proposed_improvement:
                    used_vlm = True
                    element = vlm_obs.element or "visual and copy"
                    proposed = vlm_obs.proposed_improvement
                    ref_val = (
                        ", ".join(vlm_obs.legible_text[:2])
                        or copy_snippet
                        or str(media_path or ad_id)
                    )
                else:
                    # Transparent metadata + copy-only fallback (never invent visual objects)
                    element = "headline and CTA"
                    proposed = (
                        f"Metadata/copy review only (no VLM visual inspection): keep '{cta}' CTA "
                        f"aligned with {req.success_event}; test an opening line clarifying eligibility."
                    )
                    ref_val = copy_snippet or f"CTA: {cta}" + (f" ({media_path})" if media_path else "")

                recs.append(
                    {
                        "ad_variant_id": ad_id,
                        "element": element,
                        "proposed_change": proposed,
                        "reference": ref_val,
                    }
                )
                refs.append(
                    {
                        "source_id": ad_id,
                        "detail": (
                            f"Copy '{copy_snippet or 'N/A'}', CTA '{cta}', "
                            f"media={media_info.get('media_kind', 'none')} "
                            f"({media_info.get('width', '?')}x{media_info.get('height', '?')})."
                        ),
                    }
                )

        mode = "vlm_visual" if used_vlm else "metadata_and_copy_only"
        return CreativeInsight(recommendations=recs, evidence_refs=refs, inspection_mode=mode)
