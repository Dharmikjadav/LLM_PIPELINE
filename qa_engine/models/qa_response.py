"""
QAResponse — structured output of the Final QA Engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from qa_engine import config


@dataclass
class SourceReference:
    """One citation — a page + element that supported the answer."""

    page: int
    section: str = ""
    element: str = ""    # "Table", "Chart", "Text", or specific table title
    quote: str = ""      # short quote or table value that was cited

    def to_dict(self) -> dict[str, Any]:
        return {
            "page":    self.page,
            "section": self.section,
            "element": self.element,
            "quote":   self.quote,
        }


@dataclass
class QAResponse:
    """Complete output of the Final QA Engine."""

    query: str
    answer: str
    sources: list[SourceReference] = field(default_factory=list)
    confidence: float = 0.0
    answer_type: str = "text_explanation"
    evidence_used: list[dict[str, Any]] = field(default_factory=list)
    reasoning: str = ""
    model_used: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    # True when ContextAssembler had to clip text or skip an entire table
    # because the budget didn't fit. The retry-on-not-found path uses this
    # to gate its second LLM call — if nothing was truncated, retrying
    # with a 1.5× budget can't recover anything and just doubles latency.
    evidence_truncated: bool = False

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def not_found(self) -> bool:
        """Return True if the LLM could not find the answer in the evidence."""
        return config.NOT_FOUND_PHRASE.lower() in self.answer.lower()

    @property
    def is_grounded(self) -> bool:
        """Return True if the answer cites at least one source."""
        return bool(self.sources)

    # ── Serialisation ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "query":         self.query,
            "answer":        self.answer,
            "sources":       [s.to_dict() for s in self.sources],
            "confidence":    round(self.confidence, 4),
            "answer_type":   self.answer_type,
            "evidence_used": self.evidence_used,
            "reasoning":     self.reasoning,
            "model_used":    self.model_used,
            "metadata":      self.metadata,
        }

    # ── Display ────────────────────────────────────────────────────────────────

    def format_answer(self) -> str:
        """Return a human-readable answer with citations appended."""
        lines: list[str] = [self.answer]
        if self.sources:
            src_strs = []
            for s in self.sources:
                parts = [f"Page {s.page}"]
                if s.section:
                    parts.append(s.section)
                if s.element:
                    parts.append(f"[{s.element}]")
                src_strs.append(" — ".join(parts))
            lines.append("\nSources: " + " | ".join(src_strs))
        lines.append(f"Confidence: {self.confidence:.2f}")
        return "\n".join(lines)


# ── KPIResponse (Step 10) ────────────────────────────────────────────────────


@dataclass
class KPIResponse:
    """Structured output of the sector-aware ``kpi_lookup`` intent path.

    Carries the same shape as ``QAResponse`` for compatibility with
    callers that just want ``.format_answer()`` output, but exposes
    the underlying KPI row(s) via :pyattr:`rows` so programmatic
    consumers can read ``value``, ``unit``, ``period``, etc.
    directly.

    Attributes:
        query:           Original user query.
        kpi_canonical:   Looked-up KPI key (``"rnd_pct_revenue"``).
        kpi_label:       Human-readable label (``"R&D as % of revenue"``).
        rows:            Matching ``kpis_published`` documents (already
                         dict-shaped — :class:`KPIRow.to_dict()`).
        period:          Canonical period string from the query
                         (``"FY2024"``) when one was supplied; ``None``
                         otherwise (which means rows for every period).
        sources:         Citations matching the rows (one per row).
        confidence:      Lowest confidence across the matched rows.
        not_found:       True when no matching row exists.
        metadata:        Free-form telemetry (lookup source, latencies).
    """

    query: str
    kpi_canonical: str
    kpi_label: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    period: str | None = None
    sources: list[SourceReference] = field(default_factory=list)
    confidence: float = 0.0
    not_found: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    # Compatibility shim so code that consumes ``QAResponse`` can also
    # read ``.answer`` / ``.answer_type`` from a ``KPIResponse``.
    @property
    def answer(self) -> str:
        if self.not_found:
            return config.NOT_FOUND_PHRASE
        if not self.rows:
            return config.NOT_FOUND_PHRASE
        # Render the primary row as a compact "Final Answer" line.
        primary = self.rows[0]
        unit = (primary.get("unit") or "").strip()
        currency = primary.get("currency") or ""
        value = primary.get("value")
        period = primary.get("year") or self.period or ""
        # Build a single-line answer the user can read at a glance.
        if value is None:
            return f"{primary.get('value_raw') or '—'} ({period})"
        if unit == "percent":
            return f"{value:g}% ({period})"
        if currency:
            return f"{currency} {value:,.2f} ({period})"
        if unit == "count":
            return f"{int(value):,} ({period})"
        return f"{value:g} {unit} ({period})".strip()

    @property
    def answer_type(self) -> str:
        if self.not_found:
            return "text_explanation"
        if not self.rows:
            return "text_explanation"
        unit = (self.rows[0].get("unit") or "").lower()
        if unit == "percent":
            return "percentage"
        if unit == "count":
            return "numeric"
        return "numeric"

    @property
    def is_grounded(self) -> bool:
        return bool(self.sources)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query":          self.query,
            "kpi_canonical":  self.kpi_canonical,
            "kpi_label":      self.kpi_label,
            "rows":           self.rows,
            "period":         self.period,
            "sources":        [s.to_dict() for s in self.sources],
            "confidence":     round(self.confidence, 4),
            "answer":         self.answer,
            "answer_type":    self.answer_type,
            "not_found":      self.not_found,
            "metadata":       self.metadata,
        }

    def format_answer(self) -> str:
        """Render a human-readable answer in the project's standard shape:
        ``Final Answer / Source / Confidence``."""
        lines: list[str] = [f"Final Answer: {self.answer}"]
        if self.sources:
            src_strs = []
            for s in self.sources:
                parts = [f"Page {s.page}"]
                if s.section:
                    parts.append(s.section)
                if s.quote:
                    quote = s.quote.strip()
                    if len(quote) > 140:
                        quote = quote[:137] + "…"
                    parts.append(f"\"{quote}\"")
                src_strs.append(" — ".join(parts))
            lines.append("Source: " + " | ".join(src_strs))
        lines.append(f"Confidence: {self.confidence:.2f}")
        return "\n".join(lines)
