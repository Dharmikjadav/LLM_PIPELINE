"""
Citation extraction and source building for QA answers.

The LLM is instructed to cite page numbers in its answer text. This module:
1. Extracts page-number references from the raw answer string.
2. Matches them to evidence items used in the prompt.
3. Builds a clean list of SourceReference objects.
4. Optionally injects missing citations for answers where the LLM forgot.
"""

from __future__ import annotations

import re
from typing import Any

from qa_engine.models.qa_response import SourceReference

# Patterns that indicate a page citation in the answer text.
_PAGE_CITATION_RE = re.compile(
    r"(?:"
    r"\(?\bpage\s+(\d+)\b\)?"          # "Page 42" or "(Page 42)"
    r"|p\.\s*(\d+)"                    # "p.42" or "p. 42"
    r"|\(p\.\s*(\d+)\)"               # "(p.42)"
    r")",
    re.IGNORECASE,
)

# Patterns for table citations.
_TABLE_CITATION_RE = re.compile(
    r"\b(?:table|tbl\.?)\s*[\d]*\b",
    re.IGNORECASE,
)

# Patterns for chart/image citations.
_CHART_CITATION_RE = re.compile(
    r"\b(?:chart|figure|fig\.?|graph|image)\s*[\d]*\b",
    re.IGNORECASE,
)


def extract_page_citations(answer_text: str) -> list[int]:
    """Extract all page numbers cited in the answer text.

    Returns:
        Sorted, deduplicated list of page numbers.
    """
    pages: set[int] = set()
    for m in _PAGE_CITATION_RE.finditer(answer_text):
        for group in m.groups():
            if group:
                try:
                    pages.add(int(group))
                except ValueError:
                    pass
    return sorted(pages)


def build_sources(
    answer_text: str,
    evidence_used: list[dict[str, Any]],
) -> list[SourceReference]:
    """Build SourceReference objects by matching cited pages to evidence.

    Args:
        answer_text:   The LLM's answer string.
        evidence_used: List of evidence items from ContextAssembler.

    Returns:
        List of SourceReference objects (deduped by page).
    """
    cited_pages = extract_page_citations(answer_text)
    has_table_ref = bool(_TABLE_CITATION_RE.search(answer_text))
    has_chart_ref = bool(_CHART_CITATION_RE.search(answer_text))

    # Index evidence by page number.
    evidence_by_page: dict[int, list[dict[str, Any]]] = {}
    for ev in evidence_used:
        pnum = ev.get("page_number", 0)
        evidence_by_page.setdefault(pnum, []).append(ev)

    sources: list[SourceReference] = []
    seen_pages: set[int] = set()

    # First: add pages that were explicitly cited in the answer.
    for page in cited_pages:
        if page in seen_pages:
            continue
        seen_pages.add(page)
        evs = evidence_by_page.get(page, [])
        if evs:
            # Pick the highest-priority evidence type for this page.
            ev = sorted(evs, key=lambda e: (
                0 if e.get("type") == "table" else
                1 if e.get("type") == "image_summary" else 2
            ))[0]
            element = _determine_element(ev, has_table_ref, has_chart_ref)
            sources.append(SourceReference(
                page=page,
                section=ev.get("section", ""),
                element=element,
            ))
        else:
            sources.append(SourceReference(page=page))

    # Second: if no pages cited but we have evidence, add the top evidence page.
    if not sources and evidence_used:
        top = evidence_used[0]
        sources.append(SourceReference(
            page=top.get("page_number", 0),
            section=top.get("section", ""),
            element=_determine_element(top, has_table_ref, has_chart_ref),
        ))

    return sources


def _determine_element(
    evidence_item: dict[str, Any],
    has_table_ref: bool,
    has_chart_ref: bool,
) -> str:
    ev_type = evidence_item.get("type", "")
    if ev_type == "table":
        return evidence_item.get("element", "Table")
    if ev_type == "image_summary":
        return "Chart"
    if has_table_ref:
        return "Table"
    if has_chart_ref:
        return "Chart"
    return "Text"


def inject_missing_citations(
    answer_text: str,
    sources: list[SourceReference],
) -> str:
    """If the answer mentions facts but cites no page, append a source note.

    Only appends a note — never modifies the answer substance.
    """
    if not sources:
        return answer_text
    cited = extract_page_citations(answer_text)
    if cited:
        return answer_text  # LLM already cited pages

    # Append a source note if the answer is substantive (not a not-found response).
    from qa_engine import config  # noqa: PLC0415
    if config.NOT_FOUND_PHRASE.lower() in answer_text.lower():
        return answer_text

    pages_note = ", ".join(f"Page {s.page}" for s in sources[:3])
    return f"{answer_text.rstrip()} ({pages_note})"
