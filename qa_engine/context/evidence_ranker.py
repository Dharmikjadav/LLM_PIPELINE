"""
Evidence ranking and numeric-sentence extraction.

Sorts all evidence items by priority so the context assembler fills the LLM
prompt with the most relevant content first:

  1. tables          — direct numeric data (highest priority)
  2. numeric_text    — sentences with numbers / percentages / currencies
  3. node_summary    — SearchNode summary (pre-computed, concise)
  4. section_text    — full page body text
  5. image_summary   — chart/image analysis summary (lowest priority)

When the QueryIntent specifies requires_table_data=True, the table priority
is boosted further (tables consume most of the available budget).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from qa_engine.models.qa_request import RetrievedPage


# Standard 5-tile dashboard category names baked into the vision
# page-render prompt (vision_engine/vision/prompts.py::get_page_render_prompt).
# When ALL of these appear on a page whose title is clearly not a dashboard
# (e.g. an auditor's report, MD letter, balance-sheet schedule), the vision
# model has fabricated the structure to fit the prompt schema. Observed on
# Divi's AR 2024-25 page 43 (BRSR assurance report) which got synthetic
# "Total income=₹2,929 crores; Number of board members=10" tiles attached
# despite being text-only.
_DASHBOARD_CATEGORY_NAMES = frozenset({
    "FINANCIAL", "OPERATIONAL", "ENVIRONMENTAL", "SOCIAL", "GOVERNANCE",
})
_DASHBOARD_TITLE_HINTS = (
    "highlight", "performance", "value creation", "key numbers",
    "outcomes", "business model", "snapshot",
)


def _looks_hallucinated_dashboard(img: dict[str, Any]) -> bool:
    """True when the chart JSON has the 5-tile dashboard schema attached to
    a page whose title doesn't read like a dashboard page. The fabricated
    ``categories`` / ``key_values`` / ``insights`` should be dropped before
    the LLM sees them; the prose ``summary`` is still kept."""
    cats = img.get("categories") or []
    if not cats:
        return False
    names = {
        (c.get("name") or "").strip().upper()
        for c in cats if isinstance(c, dict)
    }
    if not _DASHBOARD_CATEGORY_NAMES.issubset(names):
        return False
    title = (img.get("title") or "").lower()
    return not any(hint in title for hint in _DASHBOARD_TITLE_HINTS)


def _coerce_axis(x_axis: Any) -> list[str]:
    """Best-effort parse of the chart ``x_axis`` field into a list of labels.

    Vision models return this in three shapes depending on instruction-
    following quality:
      • already a list (``["2021","2022"]``) — keep
      • a JSON-stringified list (``'["2021","2022"]'``) — parse it
      • a comma-separated string (``"2021, 2022, 2023"``) — split it
    Anything unparseable yields ``[]`` so callers can fall back cleanly."""
    if isinstance(x_axis, list):
        return [str(v).strip() for v in x_axis if str(v).strip()]
    if not isinstance(x_axis, str):
        return []
    s = x_axis.strip()
    if not s:
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        except (ValueError, TypeError):
            pass
    if "," in s:
        return [p.strip() for p in s.split(",") if p.strip()]
    return [s]


def _coerce_values(values: Any) -> list[Any]:
    """Coerce chart series values to numbers where possible.

    LLMs occasionally return ``["1200","1500"]`` instead of ``[1200, 1500]``.
    The numeric form lets the QA model do arithmetic without re-parsing.
    Anything that can't be parsed is preserved as a stripped string."""
    if not isinstance(values, list):
        return []
    out: list[Any] = []
    for v in values:
        if isinstance(v, (int, float)):
            out.append(v)
            continue
        if isinstance(v, str):
            t = v.strip().replace(",", "")
            try:
                f = float(t)
                out.append(int(f) if f.is_integer() else f)
                continue
            except ValueError:
                pass
            if t:
                out.append(t)
    return out

# Regex: sentence that contains at least one number/currency/percentage.
# Each alternative below MUST start with `\d` so a real digit is required —
# previously `[\d,\.]+` allowed a bare `.` or `,` to satisfy the match, which
# combined with case-insensitive `Rs\.?` meant any sentence containing
# "...rs." (e.g. "transfers.", "occurs.") was misclassified as numeric and
# crowded the answer paragraph out of the LLM context budget.
_NUMERIC_RE = re.compile(
    r"[A-Z][^.!?]*"                        # sentence start
    r"(?:"
    r"\d[\d,\.]*"                           # number
    r"|(?:USD|INR|EUR|GBP|Rs\.?)\s*\d[\d,\.]*"  # currency + number
    r"|\d[\d,\.]*\s*(?:%|percent|crore|million|billion|lakh)"  # number + unit
    r")"
    r"[^.!?]*[.!?]",
    re.IGNORECASE,
)

EVIDENCE_PRIORITY: dict[str, int] = {
    "table":         1,
    "numeric_text":  2,
    "node_summary":  3,
    "section_text":  4,
    "image_summary": 5,
}


def _table_mentions_keywords(table: dict[str, Any], keywords: list[str]) -> bool:
    """True if the table is plausibly relevant to the query keywords.

    Single-token financial words like "value" or "fair" appear in many
    unrelated tables (lease tables mention "present value", "low-value",
    etc.), so a single match is not enough to assert relevance. We require
    EITHER a multi-word phrase match (which is by construction much more
    discriminating: "fair value hedge" is unambiguous) OR at least two
    distinct single-word keywords matching.

    Falls open (returns True) when the table can't be stringified, so a
    parser quirk doesn't silently hide evidence.
    """
    if not keywords:
        return True
    try:
        haystack = (
            (table.get("title") or "") + " "
            + " ".join(str(h) for h in table.get("headers", [])) + " "
            + str(table.get("rows", ""))[:1500] + " "
            + (table.get("caption") or "") + " "
            + (table.get("summary") or "")
        ).lower()
    except Exception:
        return True

    multi_word = [k.lower() for k in keywords if k and " " in k]
    single_word = [k.lower() for k in keywords if k and " " not in k and len(k) >= 3]

    # Strong signal: any multi-word phrase appears verbatim.
    if any(kw in haystack for kw in multi_word):
        return True

    # Weak signal: ≥ 2 distinct single-word keywords.
    distinct_hits = sum(1 for kw in single_word if kw in haystack)
    return distinct_hits >= 2


def extract_numeric_sentences(text: str, max_sentences: int = 8) -> list[str]:
    """Return sentences containing numeric data from a page text block."""
    if not text:
        return []
    sentences = _NUMERIC_RE.findall(text)
    # Deduplicate while preserving order.
    seen: set[str] = set()
    result: list[str] = []
    for s in sentences:
        s = s.strip()
        if s and s not in seen:
            seen.add(s)
            result.append(s)
        if len(result) >= max_sentences:
            break
    return result


def rank_evidence(
    retrieved_pages: list[RetrievedPage],
    intent: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build a priority-sorted list of evidence items from retrieved pages.

    Each item is a dict::

        {
            "priority":    int,        # 1 = highest
            "type":        str,        # "table"|"numeric_text"|...
            "content":     str,        # serialisable evidence text (set later)
            "raw":         Any,        # original object (table dict, text str, etc.)
            "page_number": int,
            "section":     str,
            "source_ref":  str,        # label for the evidence block header
        }

    Args:
        retrieved_pages: Pages with text/tables/images populated.
        intent:          QueryIntent dict (used to detect requires_table_data).

    Returns:
        List of evidence items sorted by (priority ASC, score DESC).
    """
    requires_table = bool(
        intent and intent.get("requires_table_data", False)
    )
    intent_keywords: list[str] = []
    if intent:
        intent_keywords = [
            str(k) for k in (intent.get("keywords") or []) if k
        ]
    # For definition / explanation / summary questions the answer almost
    # always lives in body paragraphs, not in scattered numeric sentences.
    # Promote section_text above numeric_text so a high-keyword-score page
    # gets its full body text into the budget before unrelated pages'
    # numeric snippets crowd it out.
    intent_label = (intent or {}).get("intent", "")
    prefer_section_text = intent_label in ("explanation", "definition", "summary")
    section_text_priority = 2 if prefer_section_text else 4
    numeric_text_priority = 4 if prefer_section_text else 2

    items: list[dict[str, Any]] = []

    def _heading_path(parent: str, section: str) -> str:
        """Build a "Parent > Section" label for source_ref. Either side may be
        empty; when both are set we render the chain so the LLM sees how the
        evidence sits within the document hierarchy."""
        parent = (parent or "").strip()
        section = (section or "").strip()
        if parent and section:
            return f"{parent} > {section}"
        return parent or section

    for page in retrieved_pages:
        pnum    = page.page_number
        section = page.section
        parent  = getattr(page, "parent_section", "") or ""
        heading = _heading_path(parent, section)
        score   = page.score

        # ── Tables ────────────────────────────────────────────────────────────
        for table in page.tables:
            # Drop tables with zero keyword overlap when the query isn't
            # explicitly asking for tabular data. Stops e.g. a BORROWINGS
            # schedule from filling the table budget on a "fair value hedges"
            # question.
            if not requires_table and intent_keywords \
               and not _table_mentions_keywords(table, intent_keywords):
                continue
            ref = f"Table — Page {pnum}, {heading}" if heading else f"Table — Page {pnum}"
            items.append({
                "priority":    1,
                "type":        "table",
                "content":     "",   # filled by assembler
                "raw":         table,
                "page_number": pnum,
                "section":     section,
                "source_ref":  ref,
                "_score":      score + (0.5 if requires_table else 0.0),
            })

        # ── Numeric sentences from text ────────────────────────────────────────
        if page.text:
            numeric_sents = extract_numeric_sentences(page.text)
            if numeric_sents:
                joined = " ".join(numeric_sents)
                ref = f"Text — Page {pnum}, {heading}" if heading else f"Text — Page {pnum}"
                items.append({
                    "priority":    numeric_text_priority,
                    "type":        "numeric_text",
                    "content":     joined,
                    "raw":         joined,
                    "page_number": pnum,
                    "section":     section,
                    "source_ref":  ref,
                    "_score":      score,
                })

        # ── Node summary ──────────────────────────────────────────────────────
        if page.node_summary:
            ref = f"Summary — Page {pnum}, {heading}" if heading else f"Summary — Page {pnum}"
            items.append({
                "priority":    3,
                "type":        "node_summary",
                "content":     page.node_summary,
                "raw":         page.node_summary,
                "page_number": pnum,
                "section":     section,
                "source_ref":  ref,
                "_score":      score,
            })

        # ── Full page text ────────────────────────────────────────────────────
        if page.text:
            ref = f"Text — Page {pnum}, {heading}" if heading else f"Text — Page {pnum}"
            items.append({
                "priority":    section_text_priority,
                "type":        "section_text",
                "content":     page.text,
                "raw":         page.text,
                "page_number": pnum,
                "section":     section,
                "source_ref":  ref,
                "_score":      score,
            })

        # ── Image / chart summaries ───────────────────────────────────────────
        for img in page.images:
            summary = img.get("summary", "")
            img_type = img.get("type", "image")
            if not summary:
                continue
            # Drop fabricated dashboard tiles on non-dashboard pages. The
            # prose summary still reaches the LLM as evidence; only the
            # invented numeric structure is suppressed.
            if _looks_hallucinated_dashboard(img):
                img = {
                    **img,
                    "categories": [],
                    "key_values": [],
                    "insights": [],
                    "chart_type": "",
                    "series": [],
                    "trend": "",
                    "diagram_type": "",
                    "components": [],
                    "edges": [],
                    "flow_direction": "",
                }
            # Dashboard / infographic pages — render the column-grouped
            # categories explicitly so the LLM sees which KPI belongs to
            # which column (financial vs environmental vs governance). This
            # is the fix for the dashboard-page failure where flattened
            # key_values caused label/value swaps in answers.
            categories_str = ""
            categories = img.get("categories") or []
            if categories:
                cat_lines: list[str] = []
                for cat in categories[:8]:
                    if not isinstance(cat, dict):
                        continue
                    name = (cat.get("name") or "").strip()
                    cat_item_list = cat.get("items") or []
                    rendered = []
                    for it in cat_item_list[:12]:
                        if not isinstance(it, dict):
                            continue
                        label = (it.get("label") or "").strip()
                        value = (it.get("value") or "").strip()
                        unit  = (it.get("unit")  or "").strip()
                        if value and unit:
                            rendered.append(f"{label}={value} {unit}")
                        elif value:
                            rendered.append(f"{label}={value}")
                        elif label:
                            rendered.append(label)
                    if rendered:
                        prefix = f"{name}: " if name else ""
                        cat_lines.append(prefix + ", ".join(rendered))
                if cat_lines:
                    categories_str = "  Categories:\n    " + "\n    ".join(cat_lines)
            kv_str = ""
            kvs = img.get("key_values", [])
            # When categories already covered the data, skip key_values to
            # avoid duplicate text in the LLM context (the dashboard prompt
            # mirrors categories into key_values as a backward-compat
            # convenience). For pages with no categories, show up to 16
            # key_values (was 5 — too tight for dashboard back-compat path).
            kv_cap = 0 if categories else 16
            if kv_cap and kvs:
                kv_parts: list[str] = []
                for kv in kvs[:kv_cap]:
                    label = (kv.get("label") or "").strip()
                    value = (kv.get("value") or "").strip()
                    unit  = (kv.get("unit")  or "").strip()
                    cat   = (kv.get("category") or "").strip()
                    if value and unit:
                        item_str = f"{label}={value} {unit}"
                    elif value:
                        item_str = f"{label}={value}"
                    else:
                        item_str = label
                    if cat:
                        item_str = f"[{cat}] {item_str}"
                    kv_parts.append(item_str)
                kv_str = "  Key values: " + ", ".join(kv_parts)
            insight_str = ""
            insights = img.get("insights", [])
            if insights:
                insight_str = "  Insights: " + "; ".join(insights[:3])
            # Structured chart shape (chart_type/x_axis/series/trend) — when
            # present, render as one machine-readable line so the LLM can
            # reason about exact numeric values without parsing prose.
            chart_str = ""
            series = img.get("series") or []
            trend = (img.get("trend") or "").strip()
            axis_labels = _coerce_axis(img.get("x_axis"))
            if series:
                axis_part = f" over {axis_labels}" if axis_labels else ""
                rendered_series: list[str] = []
                for s in series[:4]:
                    if not isinstance(s, dict):
                        continue
                    name = (s.get("name") or "").strip()
                    vals = _coerce_values(s.get("values"))[:8]
                    if not (name or vals):
                        continue
                    rendered_series.append(f"{name}={vals}")
                series_part = "; ".join(rendered_series)
                if series_part:
                    chart_str = f"  Series{axis_part}: {series_part}"
            if trend:
                chart_str = f"{chart_str}  Trend: {trend}" if chart_str else f"  Trend: {trend}"
            # Diagram structure (diagram_type/components/edges/flow_direction)
            # — when present, render as a compact graph spec so the LLM can
            # answer questions like "what's downstream of the API gateway".
            diagram_str = ""
            diagram_type = (img.get("diagram_type") or "").strip()
            if diagram_type:
                components = img.get("components") or []
                edges = img.get("edges") or []
                flow_direction = (img.get("flow_direction") or "").strip()
                diagram_str = f"  Diagram: {diagram_type}"
                if components:
                    comp_str = "; ".join(
                        f"{c.get('id','')}={c.get('label','')}"
                        for c in components[:8]
                        if c.get("label")
                    )
                    if comp_str:
                        diagram_str += f"  Components: {comp_str}"
                if edges:
                    edge_str = "; ".join(
                        f"{e.get('from','')}->{e.get('to','')}" + (
                            f" ({e.get('label')})" if e.get("label") else ""
                        )
                        for e in edges[:10]
                    )
                    if edge_str:
                        diagram_str += f"  Edges: {edge_str}"
                if flow_direction:
                    diagram_str += f"  Flow: {flow_direction}"
            content = f"{summary}{categories_str}{kv_str}{insight_str}{chart_str}{diagram_str}".strip()
            # Prefer the more specific label in the source ref so the LLM
            # can cite "Diagram (architecture)" instead of "Chart (image)"
            # when the underlying image is a diagram.
            label_kind = diagram_type if diagram_type else img_type
            ref_kind = "Diagram" if diagram_type else "Chart"
            ref = (
                f"{ref_kind} ({label_kind}) — Page {pnum}, {heading}"
                if heading else f"{ref_kind} ({label_kind}) — Page {pnum}"
            )
            items.append({
                "priority":    5,
                "type":        "image_summary",
                "content":     content,
                "raw":         img,
                "page_number": pnum,
                "section":     section,
                "source_ref":  ref,
                "_score":      score,
            })

    # Sort: priority ASC, then score DESC.
    items.sort(key=lambda x: (x["priority"], -x.get("_score", 0.0)))

    # Cross-page dedup: many corporate reports repeat the same KPI table or
    # paragraph across pages (e.g. "Performance Highlights" reprinted in the
    # CEO letter and again in MD&A). Keeping all copies wastes the type
    # budget; keep only the highest-scoring page per (type, content_hash).
    # Numeric snippets get a coarser hash that strips whitespace + casing so
    # near-identical phrasing collapses too.
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for it in items:
        ev_type = it["type"]
        if ev_type == "table":
            raw = it.get("raw") or {}
            payload = json.dumps(
                {
                    "h": raw.get("headers") or [],
                    "r": (raw.get("rows") or [])[:4],
                    "t": raw.get("title") or "",
                },
                sort_keys=True, default=str,
            )
        elif ev_type == "image_summary":
            raw = it.get("raw") or {}
            payload = json.dumps(
                {
                    "s": (raw.get("summary") or "")[:200],
                    "k": (raw.get("key_values") or [])[:6],
                    "c": (raw.get("categories") or [])[:4],
                },
                sort_keys=True, default=str,
            )
        else:
            payload = re.sub(r"\s+", " ", str(it.get("content", ""))).strip().lower()[:600]
        digest = hashlib.sha1(payload.encode("utf-8", errors="ignore")).hexdigest()
        key = (ev_type, digest)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(it)
    return deduped
