"""Pull KPIs out of table_engine table JSON files.

Strategy
────────
For each table:
  1. Read header row → detect year columns (e.g. "FY24", "March 31, 2024").
  2. For each body row:
     a. The first non-empty cell is treated as the row label.
     b. Match the label against ``catalog.match_label``.
     c. If matched, scan remaining cells for numeric values; pair each
        numeric cell with the year detected for its column.
  3. Emit one KPIRow per (matched-label, year) pair.

We accept noisy Camelot/pdfplumber output: cells often span multiple
"columns" because the OCR splits them, so we tolerate empty cells and
multi-cell labels by joining the first ``label_lookahead`` cells before
matching. Extraction is purely heuristic — false negatives are preferred
over false positives.
"""

from __future__ import annotations

from typing import Any, Iterable

from kpi_engine import config
from kpi_engine.catalog import match_label
from kpi_engine.models.kpi import KPIRow
from kpi_engine.normalizer import (
    parse_consolidation,
    parse_quarter,
    parse_value,
    parse_year,
)


# How many leading cells of a row we glue together to look for a label match.
# Camelot frequently splits a single label like "Revenue from operations"
# across 3-4 cells.
LABEL_LOOKAHEAD = 4


def _coerce_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def _column_years(headers: list[Any]) -> list[str | None]:
    """One year per column, or None where no year is detectable."""
    return [parse_year(_coerce_str(h)) for h in headers]


def _row_label(row: list[Any], lookahead: int = LABEL_LOOKAHEAD) -> str:
    """Glue the first ``lookahead`` cells together to form a label string."""
    parts: list[str] = []
    for cell in row[:lookahead]:
        s = _coerce_str(cell)
        if s:
            parts.append(s)
    return " ".join(parts)


def _row_context(row: list[Any]) -> str:
    return " | ".join(_coerce_str(c) for c in row if _coerce_str(c))


def _is_numeric(cell: Any) -> bool:
    """True when the cell parses to a real number (not ratio-zero / not raw)."""
    val, unit, _ = parse_value(_coerce_str(cell))
    return val is not None and unit not in ("raw",)


def extract_from_table(
    table:  dict[str, Any],
    doc_id: str,
    section: str | None = None,
) -> list[KPIRow]:
    """Return KPIRows extracted from a single table_engine table dict."""
    rows_out: list[KPIRow] = []

    page = int(table.get("page_number") or 0)
    if page <= 0:
        return rows_out

    table_id = table.get("table_id") or None
    headers  = list(table.get("headers") or [])
    rows     = list(table.get("rows") or [])
    title    = _coerce_str(table.get("title"))

    col_years = _column_years(headers)
    # Per-table consolidation/standalone basis — derived from the table
    # title + section heading. Falls back to None when neither is set.
    table_consolidation = parse_consolidation(title, section)
    # Per-table quarter — when the whole table is one period (e.g. a Q3
    # results press release), every cell shares it. Cell-level quarter
    # below overrides if a specific column header carries one.
    table_quarter = parse_quarter(title) or parse_quarter(section)

    for body in rows:
        if not isinstance(body, list) or not body:
            continue

        label = _row_label(body)
        if not label:
            continue

        defn = match_label(label)
        if defn is None:
            continue

        ctx = _row_context(body)
        # Row-level consolidation override (some tables carry both
        # consolidated AND standalone rows for the same KPI — the row
        # label or its context disambiguates).
        row_consolidation = parse_consolidation(label, ctx) or table_consolidation
        # Walk the remaining cells (after the label cells) for numeric values.
        # We don't strictly know where the label ends, so we look at any cell
        # that parses to a number — and pair it with the year of its column.
        seen_value_keys: set[tuple[str, float]] = set()
        for col_idx, cell in enumerate(body):
            cell_s = _coerce_str(cell)
            if not cell_s:
                continue
            val, unit, currency = parse_value(cell_s)
            if val is None or unit == "raw":
                continue
            # Skip cells that look like the label itself (years embedded in
            # the label text, page numbers, etc.) by requiring a non-zero or
            # explicitly-percent value.
            if unit not in ("percent", "inr", "usd", "eur", "gbp", "jpy", "number"):
                continue

            # Year: column header → label → table title (in priority order).
            header_str = _coerce_str(headers[col_idx]) if col_idx < len(headers) else ""
            year = (col_years[col_idx] if col_idx < len(col_years) else None) \
                   or parse_year(label) or parse_year(title)
            # Quarter: column header is the strongest signal (e.g. "Q3FY24"
            # column), then row label, then per-table fallback.
            quarter = (parse_quarter(header_str)
                       or parse_quarter(label)
                       or table_quarter)

            key = (year or "", val)
            if key in seen_value_keys:
                continue
            seen_value_keys.add(key)

            rows_out.append(KPIRow(
                doc_id=doc_id,
                page=page,
                kpi_name=label[:120],
                kpi_canonical=defn.canonical,
                category=defn.category,
                value_raw=cell_s,
                value=val,
                unit=unit,
                currency=currency,
                year=year,
                period_quarter=quarter,
                is_consolidated=row_consolidation,
                section=section or title or None,
                context=ctx[:400],
                source_type="table",
                table_id=table_id,
                confidence=config.TABLE_CONFIDENCE_BASE,
            ))

    return rows_out


def extract_from_tables(
    tables:  Iterable[dict[str, Any]],
    doc_id:  str,
    section_for_page: dict[int, str] | None = None,
) -> list[KPIRow]:
    """Apply ``extract_from_table`` over an iterable of tables."""
    rows: list[KPIRow] = []
    for t in tables:
        page = int(t.get("page_number") or 0)
        section = (section_for_page or {}).get(page)
        rows.extend(extract_from_table(t, doc_id=doc_id, section=section))
    return rows
