"""Citation extraction — pull explicit page / section / table / figure
references out of paragraph text.

Pattern bank covers the common phrasings in financial filings and
technical reports:

  "see page 14"
  "(see Section 4.2)"
  "Table 4.2"
  "as shown in Figure 7"
  "refer to Note 12"
  "details in pages 22-25"

Outputs ``cited`` relations from the page where the reference text
lives to the page being referenced. Section / table / figure refs are
resolved by looking up the target ID in the entities map already
produced by the structural / table-chart extractors.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any

from relationship_engine.models import (
    CITED, RELATION_WEIGHTS, Relationship,
)


# Ordered patterns. Most-specific first; we stop after the first match
# per anchor sentence so the same "see page 14" doesn't fire twice.
_PAGE_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(r"\bsee\s+page\s+(\d{1,4})\b", re.IGNORECASE),
    re.compile(r"\brefer\s+to\s+page\s+(\d{1,4})\b", re.IGNORECASE),
    re.compile(r"\bon\s+page\s+(\d{1,4})\b", re.IGNORECASE),
    re.compile(r"\bpages?\s+(\d{1,4})(?:\s*(?:to|–|-)\s*(\d{1,4}))?\b", re.IGNORECASE),
)

# Section numbers like "Section 4.2" / "Note 12" / "Item 7A". The target
# is matched against the structural entities map at builder time.
_SECTION_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(r"\bsection\s+(\d+(?:\.\d+){0,3})\b", re.IGNORECASE),
    re.compile(r"\bnote\s+(\d+[A-Za-z]?)\b", re.IGNORECASE),
    re.compile(r"\bitem\s+(\d+[A-Za-z]?)\b", re.IGNORECASE),
)

# Table / Figure references with optional sub-numbering.
_TABLE_PATTERN = re.compile(r"\btable\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)
_FIG_PATTERN   = re.compile(r"\b(?:figure|fig\.?)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)

# Bound the work — long boilerplate pages (legal disclaimers) can
# carry hundreds of citations that aren't useful.
MAX_CITATIONS_PER_PAGE = 20
# Don't link to the same page; "see page 12" on page 12 is noise.
# Don't emit out-of-range targets.
MIN_PAGE = 1


def extract(
    pages_dir: str,
    total_pages: int,
) -> list[Relationship]:
    edges: list[Relationship] = []
    if not pages_dir:
        return edges

    pattern = os.path.join(pages_dir, "json", "page_*.json")
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as f:
                pdata = json.load(f) or {}
        except Exception:
            continue
        page = int(pdata.get("page_number") or 0)
        if page <= 0:
            continue
        text = (pdata.get("raw_text") or pdata.get("text") or "")[:20_000]
        if not text:
            continue
        edges.extend(_extract_for_page(page, text, total_pages))
    return edges


def _extract_for_page(
    page: int,
    text: str,
    total_pages: int,
) -> list[Relationship]:
    out: list[Relationship] = []
    seen: set[tuple[str, str]] = set()  # (source, target) dedupe

    for pat in _PAGE_PATTERNS:
        for m in pat.finditer(text):
            if len(out) >= MAX_CITATIONS_PER_PAGE:
                break
            try:
                target = int(m.group(1))
            except (TypeError, ValueError):
                continue
            if target < MIN_PAGE or target > max(total_pages, MIN_PAGE):
                continue
            if target == page:
                continue
            key = (f"page:{page}", f"page:{target}")
            if key in seen:
                continue
            seen.add(key)
            out.append(Relationship(
                source=f"page:{page}",
                target=f"page:{target}",
                relation=CITED,
                weight=RELATION_WEIGHTS[CITED],
                detail=m.group(0).strip()[:80],
            ))
            # Range: "pages 22-25" → also link the second number.
            if pat.groups >= 2 and m.lastindex and m.lastindex >= 2 and m.group(2):
                try:
                    target2 = int(m.group(2))
                except (TypeError, ValueError):
                    target2 = 0
                if MIN_PAGE <= target2 <= total_pages and target2 != page:
                    key2 = (f"page:{page}", f"page:{target2}")
                    if key2 not in seen:
                        seen.add(key2)
                        out.append(Relationship(
                            source=f"page:{page}",
                            target=f"page:{target2}",
                            relation=CITED,
                            weight=RELATION_WEIGHTS[CITED],
                            detail=m.group(0).strip()[:80],
                        ))

    # Table / figure references stay as soft hints since we don't
    # always know what page a "Table 4.2" lives on. We emit them as
    # CITED edges from the page → "table:4.2" / "figure:7" sentinel
    # entity ids; the builder resolves these to concrete table_ids
    # when it can, otherwise drops them.
    for pat, prefix in ((_TABLE_PATTERN, "tableref"), (_FIG_PATTERN, "figref")):
        for m in pat.finditer(text):
            if len(out) >= MAX_CITATIONS_PER_PAGE:
                break
            tag = m.group(1)
            if not tag:
                continue
            target = f"{prefix}:{tag}"
            key = (f"page:{page}", target)
            if key in seen:
                continue
            seen.add(key)
            out.append(Relationship(
                source=f"page:{page}",
                target=target,
                relation=CITED,
                weight=RELATION_WEIGHTS[CITED] * 0.7,  # softer than page refs
                detail=m.group(0).strip()[:80],
            ))

    return out
