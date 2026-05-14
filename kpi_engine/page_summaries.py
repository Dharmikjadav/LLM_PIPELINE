"""Per-page KPI summaries — one short line per page that has any KPI rows.

Output format (JSON dict keyed by page number as a string)::

    {
      "142": "Asia Revenue Growth: 18% (2024); EBITDA Margin: 23% (2024); R&D: 240M",
      "143": "Revenue: 5,100 cr (2024); PAT: 850 cr (2024)"
    }

Used by query.py to inject a "PAGE KPI SNAPSHOTS" block alongside the
regular evidence when retrieved pages happen to have KPI data — gives the
LLM a structured one-line view of each page's headline numbers without
re-reading every table.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Any

# How many KPI rows we surface per page in the summary line. The full set
# is still in by_page/p_NNN.json — this is a prompt-friendly compression.
MAX_KPIS_PER_PAGE_SUMMARY = 5


def build_page_summaries(
    rows:       list[dict[str, Any]],
    output_dir: str,
) -> dict[str, str]:
    """Build {page_number_str: summary_line} and write to disk.

    Returns the same dict so callers can log a count.
    """
    by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        try:
            page = int(r.get("page") or 0)
        except (TypeError, ValueError):
            continue
        if page > 0:
            by_page[page].append(r)

    summaries: dict[str, str] = {}
    for page, page_rows in by_page.items():
        line = _summarize(page_rows)
        if line:
            summaries[str(page)] = line

    out_path = os.path.join(output_dir, "json", "page_summaries.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    return summaries


def _summarize(page_rows: list[dict[str, Any]]) -> str:
    """Render the top-N highest-confidence rows as a single semicolon-joined line.

    Each item is rendered as ``<KPI Name>: <value_raw>(<year>)``. We keep
    ``value_raw`` (rather than the normalised numeric) so the LLM sees the
    exact form the document uses.
    """
    if not page_rows:
        return ""
    # Highest confidence first; tie-break by canonical name for determinism.
    ordered = sorted(
        page_rows,
        key=lambda r: (-float(r.get("confidence") or 0),
                       str(r.get("kpi_canonical") or "")),
    )
    seen_canonical: set[str] = set()
    bullets: list[str] = []
    for r in ordered:
        canonical = str(r.get("kpi_canonical") or "")
        if canonical in seen_canonical:
            # Skip duplicates of the same KPI on the same page (e.g. one
            # extracted from a table and one from prose).
            continue
        seen_canonical.add(canonical)

        name = (r.get("kpi_name")
                or canonical.replace("_", " ").title()
                or "?")
        # Trim long prose-extracted "names" — the user prefers compact lines.
        if len(name) > 50:
            name = name[:50].rsplit(" ", 1)[0] + "…"

        raw  = str(r.get("value_raw") or "?").strip()
        # value_raw can be a long sentence in prose-extracted rows — clip.
        if len(raw) > 60:
            raw = raw[:60].rsplit(" ", 1)[0] + "…"

        year = str(r.get("year") or "").strip()
        suffix = f" ({year})" if year else ""
        bullets.append(f"{name}: {raw}{suffix}")
        if len(bullets) >= MAX_KPIS_PER_PAGE_SUMMARY:
            break

    return "; ".join(bullets)


# ── Loader ───────────────────────────────────────────────────────────────────

def load_page_summaries(kpi_output_dir: str) -> dict[int, str]:
    """Read ``<dir>/json/page_summaries.json`` keyed by integer page number.

    Returns ``{}`` when the file is missing or malformed.
    """
    path = os.path.join(kpi_output_dir, "json", "page_summaries.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[int, str] = {}
    for k, v in raw.items():
        try:
            out[int(k)] = str(v)
        except (TypeError, ValueError):
            continue
    return out
