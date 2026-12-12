"""Campaign brief loader and retriever."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CampaignBrief:
    campaign_id: str
    title: str
    about: str
    primary_metric: str
    qualifying_outcome: str
    budget_text: str
    deadline_text: str
    raw_text: str
    filepath: str


_CID_RE = re.compile(r"`(campaign_\d+)`")
_SECTION_RE = re.compile(r"(?m)^##\s+(.+?)\s*$")


class BriefRetriever:
    def __init__(self, briefs_dir: Path) -> None:
        self.briefs: dict[str, CampaignBrief] = {}
        for p in sorted(briefs_dir.glob("*.md")):
            raw = p.read_text(encoding="utf-8", errors="replace")
            m = _CID_RE.search(raw)
            if not m:
                continue
            cid = m.group(1)
            title_line = raw.splitlines()[0].lstrip("# ").strip() if raw else p.stem
            about = self._extract_section(raw, "What the campaign is about")
            crit = self._extract_section(raw, "Success criteria")
            budget = self._extract_section(raw, "Budget")
            primary_m = self._extract_bullet(crit, "Primary metric")
            qual_m = self._extract_bullet(crit, "Qualifying outcome")
            deadline_m = self._extract_bullet(budget, "Decision deadline")
            self.briefs[cid] = CampaignBrief(
                campaign_id=cid,
                title=title_line,
                about=about,
                primary_metric=primary_m,
                qualifying_outcome=qual_m,
                budget_text=budget,
                deadline_text=deadline_m,
                raw_text=raw,
                filepath=p.name,
            )

    @staticmethod
    def _extract_section(text: str, heading: str) -> str:
        matches = list(_SECTION_RE.finditer(text))
        for i, m in enumerate(matches):
            if m.group(1).strip().lower() == heading.lower():
                start = m.end()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                return text[start:end].strip()
        return ""

    @staticmethod
    def _extract_bullet(text: str, label: str) -> str:
        pat = re.compile(rf"\*\*{re.escape(label)}\*\*\s*(.+)")
        m = pat.search(text)
        return m.group(1).strip() if m else ""

    def get(self, campaign_id: str) -> CampaignBrief | None:
        return self.briefs.get(campaign_id)
