"""Extract bullet-list groups from a page's raw text.

Many corporate / financial PDFs use bullet lists for board charters,
KPI summaries, terms of reference, lists of risks, and so on. PyMuPDF
dumps these as plain text lines starting with a bullet character.
The table extractors then sometimes mistake the indented layout for
a 2-column table — even with our prose-detection validators in place
that's an extra processing cost we'd rather avoid.

This module captures bullet lists as a first-class structure on the
page so:
  1. The QA engine can quote individual points instead of treating the
     whole list as one prose blob.
  2. The table extractors are no longer the only path that "sees" the
     list, removing the temptation to misclassify it.

Output shape (per page):
    [{"marker": "•", "section": str, "points": [str, str, ...]}]
"""

from __future__ import annotations

import re
from typing import Any

# Bullet marker characters we recognise. Skipping plain "-" and "*" since
# they generate too many false positives (they appear as separators or in
# financial schedules to denote "—" / "no value").
_BULLET_CHARS = "•▪●▫◦▸▹‣⁃"
_BULLET_LINE_RE = re.compile(rf"^([{_BULLET_CHARS}])\s+(.+)$")
_MIN_GROUP_SIZE = 2  # require ≥2 bullets to count as a real list


def extract_bullets(raw_text: str) -> list[dict[str, Any]]:
    """Return a list of bullet groups found on the page.

    Each group represents a contiguous run of bullets sharing the same
    marker. Continuation lines (text without a marker, sandwiched between
    a bullet and the next bullet/blank line) are folded into the most
    recent point so multi-line bullets render as one entry.

    The ``section`` field captures up to the last few non-bullet lines
    immediately above the group — typically the heading / lead-in
    sentence. Truncated to 200 chars to avoid bloating page JSON.
    """
    if not raw_text:
        return []

    lines = raw_text.splitlines()
    groups: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    section_buffer: list[str] = []

    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].lstrip()
        match = _BULLET_LINE_RE.match(stripped)

        if match:
            marker, point_text = match.group(1), match.group(2).strip()

            # Fold continuation lines (non-blank, non-bullet) into this point.
            j = i + 1
            while j < n:
                nxt = lines[j].lstrip()
                if not nxt:
                    break
                if _BULLET_LINE_RE.match(nxt):
                    break
                point_text += " " + nxt
                j += 1

            # Start a new group if marker changes or no group is open.
            if current is None or current["marker"] != marker:
                if current and len(current["points"]) >= _MIN_GROUP_SIZE:
                    groups.append(current)
                section = " ".join(section_buffer[-3:]).strip()
                if len(section) > 200:
                    section = section[-200:]
                current = {
                    "marker": marker,
                    "section": section,
                    "points": [],
                }
                section_buffer = []

            current["points"].append(_squash_ws(point_text))
            i = j
        else:
            # Non-bullet line.
            if stripped:
                section_buffer.append(stripped)
                if len(section_buffer) > 5:
                    section_buffer = section_buffer[-3:]
                # A meaningful chunk of prose closes any open group.
                if current and len(current["points"]) >= _MIN_GROUP_SIZE:
                    groups.append(current)
                current = None
            i += 1

    if current and len(current["points"]) >= _MIN_GROUP_SIZE:
        groups.append(current)

    return groups


def _squash_ws(text: str) -> str:
    """Collapse internal whitespace so wrapped bullets render cleanly."""
    return re.sub(r"\s+", " ", text).strip()
