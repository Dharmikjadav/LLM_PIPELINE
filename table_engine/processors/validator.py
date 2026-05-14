"""
Table validation — checks structural integrity and adjusts confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from table_engine import config
from table_engine.models.table_data import ExtractedTable

_BULLET_MARKERS = {"•", "▪", "●", "▫", "◦", "*", "-", "—", "–"}
_DIGIT_RE = re.compile(r"\d")


@dataclass
class ValidationResult:
    is_valid: bool
    issues: list[str] = field(default_factory=list)
    confidence_adjustment: float = 0.0  # negative value subtracted from confidence


def validate_table(table: ExtractedTable) -> ValidationResult:
    """Check structural integrity of the table and return a ValidationResult.

    Checks performed:
    - Minimum row count (MIN_ROWS).
    - Minimum column count (MIN_COLS).
    - Row length consistency (short/long rows).
    - All-empty rows.
    - All-empty columns.
    - Duplicate header names.
    """
    issues: list[str] = []
    adj = 0.0

    all_rows = table.rows
    col_count = len(table.headers) or (max((len(r) for r in all_rows), default=0))

    # ── Min rows ───────────────────────────────────────────────────────────────
    if len(all_rows) < config.MIN_ROWS:
        issues.append(f"too few rows ({len(all_rows)} < {config.MIN_ROWS})")
        return ValidationResult(is_valid=False, issues=issues,
                                confidence_adjustment=-1.0)

    # ── Min cols ───────────────────────────────────────────────────────────────
    if col_count < config.MIN_COLS:
        issues.append(f"too few columns ({col_count} < {config.MIN_COLS})")
        return ValidationResult(is_valid=False, issues=issues,
                                confidence_adjustment=-1.0)

    # ── Melted-cell corruption ────────────────────────────────────────────────
    # Camelot lattice can collapse a multi-column table into one cell with
    # many embedded newlines, leaving col_count <= 2 and identical strings
    # repeated across every row. Reject these outright — the markdown
    # serializer and the LLM cannot recover anything useful from them.
    if all_rows and col_count <= 2:
        first_cell = (all_rows[0][0] or "") if all_rows[0] else ""
        if first_cell.count("\n") >= 3:
            issues.append("melted cell with embedded newlines — extraction failed")
            return ValidationResult(is_valid=False, issues=issues,
                                    confidence_adjustment=-1.0)

    # ── Duplicated-content corruption ─────────────────────────────────────────
    # If column 0 holds the same string in every row, the extractor produced
    # one repeated mash instead of distinct row data.
    if len(all_rows) >= 3:
        col0 = [(r[0] or "").strip() for r in all_rows if r]
        if col0 and len({c for c in col0 if c}) == 1 and len(col0[0]) > 30:
            issues.append("identical text in every row 0 — extraction collapsed")
            return ValidationResult(is_valid=False, issues=issues,
                                    confidence_adjustment=-1.0)

    # ── Prose / bullet-list mistaken for a table ──────────────────────────────
    # Camelot stream eagerly classifies indented prose and bulleted lists as
    # 2-column tables. Score the candidate against five "looks-like-prose"
    # signals; reject when at least four fire so a real text-heavy table
    # (e.g. risk-factor descriptions in a 3-col layout with proper headers)
    # still survives.
    if _looks_like_prose_table(table, col_count):
        issues.append("prose-mistaken-for-table")
        return ValidationResult(is_valid=False, issues=issues,
                                confidence_adjustment=-1.0)

    # ── Row length consistency ─────────────────────────────────────────────────
    expected_len = col_count
    bad_rows = sum(1 for r in all_rows if len(r) != expected_len)
    if bad_rows:
        issues.append(f"{bad_rows} row(s) have inconsistent column count")
        adj -= min(0.10, bad_rows * 0.02)

    # ── All-empty rows ─────────────────────────────────────────────────────────
    empty_rows = sum(1 for r in all_rows if all(not c.strip() for c in r))
    if empty_rows:
        issues.append(f"{empty_rows} all-empty row(s)")
        adj -= min(0.05, empty_rows * 0.01)

    # ── All-empty columns ─────────────────────────────────────────────────────
    if all_rows and col_count:
        for col_i in range(col_count):
            col_vals = [r[col_i] for r in all_rows if col_i < len(r)]
            if all(not v.strip() for v in col_vals):
                issues.append(f"column {col_i} is entirely empty")
                adj -= 0.03

    # ── Duplicate headers ─────────────────────────────────────────────────────
    if table.headers:
        seen: set[str] = set()
        dups: set[str] = set()
        for h in table.headers:
            norm = h.strip().lower()
            if norm in seen:
                dups.add(norm)
            seen.add(norm)
        if dups:
            issues.append(f"duplicate headers: {sorted(dups)}")
            adj -= 0.05

    table.confidence = max(0.0, table.confidence + adj)
    return ValidationResult(is_valid=True, issues=issues, confidence_adjustment=adj)


def _looks_like_prose_table(table: ExtractedTable, col_count: int) -> bool:
    """Score the table against five prose-y signals; True when ≥4 fire."""
    rows = table.rows or []
    if not rows:
        return False
    score = 0

    # Signal 1: ≥40 % of column-0 cells are bullet markers or empty.
    col0 = [(r[0] or "").strip() for r in rows if r]
    if col0:
        bulletish = sum(
            1 for c in col0
            if not c or c in _BULLET_MARKERS or (len(c) <= 2 and c[0] in _BULLET_MARKERS)
        )
        if bulletish / len(col0) >= 0.40:
            score += 1

    # Signal 2: headers look like sentence fragments.
    headers = [h.strip() for h in (table.headers or []) if h.strip()]
    if headers:
        fragmenty = sum(
            1 for h in headers
            if (h[0].islower() if h[:1].isalpha() else False) or h.endswith(".")
        )
        if fragmenty / len(headers) >= 0.5:
            score += 1

    # Signal 3: at least one cell holds long prose (>100 chars) AND the
    # table has zero numeric digits anywhere — averages get diluted by
    # bullet cells, so we look for *presence* of long text instead.
    flat_cells = [
        (c or "").strip() for r in rows for c in r if (c or "").strip()
    ]
    if flat_cells:
        has_long_prose = any(len(c) > 100 for c in flat_cells)
        has_digits = any(_DIGIT_RE.search(c) for c in flat_cells)
        if has_long_prose and not has_digits:
            score += 1

    # Signal 4: ≥50 % of cells contain a comma AND end with a period.
    if flat_cells:
        sentency = sum(
            1 for c in flat_cells
            if "," in c and c.endswith(".")
        )
        if sentency / len(flat_cells) >= 0.50:
            score += 1

    # Signal 5: stream-only 2-column table (the over-extraction signature).
    if (table.extraction_method == "camelot_stream"
            and col_count <= 2):
        score += 1

    # Signal 6: fragmentary headers — ≥40 % of header cells are ≤5 chars or
    # empty. pdfplumber's text strategy splits multi-column prose into many
    # narrow "columns" so the headers come out as short fragments like
    # "ited", "2-23", "ge". 5 chars is the sweet spot — it catches these
    # without flagging real headers like "Total" (5 chars exactly: only 1
    # of 8 cells in NOTE 3A(I) hits, well below the 40% cutoff).
    if headers and len(headers) >= 5:
        fragments = sum(1 for h in headers if len(h) <= 5)
        if fragments / len(headers) >= 0.40:
            score += 1

    # Signal 7: duplicate headers — real tables have unique column names.
    # The MD's Message case had "ge" repeated 5 times across 9 headers.
    if headers and len(headers) >= 4:
        dup_count = len(headers) - len({h.lower() for h in headers if h})
        if dup_count >= 2 and dup_count / len(headers) >= 0.30:
            score += 1

    # Signal 8: pdfplumber's "text" strategy with many columns. The "text"
    # fallback fires only when the "lines" strategy finds no ruled table —
    # so when it returns ≥5 columns the result is almost always multi-column
    # prose (executive letters, magazine layouts) shredded into a fake grid.
    plumber_strategy = table.metadata.get("plumber_strategy", "")
    if (table.extraction_method == "plumber"
            and plumber_strategy == "text"
            and col_count >= 5):
        score += 1

    # Signal 9: very high column count. Real financial tables max at ~8-9
    # columns. ≥10 is almost always page-text fragmentation (running headers,
    # KPI infographic spreads with 6 charts side-by-side, etc.).
    if col_count >= 10:
        score += 1

    return score >= 4
