"""Render extracted table dicts for inclusion in an LLM prompt.

When the table dict carries structured ``cells`` (built by
``table_engine.processors.cells_builder.build_cells``), each cell is rendered
as a self-describing fact:

    - <row label> | <column header> = <value> <units>

This format is robust to column-shift bugs and merged cells: every line names
both axes explicitly, so the LLM cannot misalign columns. When ``cells`` is
absent (legacy JSON) the function falls back to the markdown grid renderer.
"""

from __future__ import annotations

from qa_engine import config


def table_to_markdown(
    table: dict,
    max_rows: int = config.MAX_TABLE_ROWS,
) -> str:
    """Render one table dict as a labelled fact list (or markdown grid).

    Args:
        table:    ExtractedTable.to_dict() or compatible dict.
        max_rows: For the legacy grid path, truncate data rows beyond this
                  limit. For the cells path this is interpreted as a per-row
                  bound; the total facts cap is ``max_rows * MAX_FACT_COLS``.

    Returns:
        Formatted string ready for inclusion in an LLM prompt.
    """
    page_num = table.get("page_number", "?")
    title    = table.get("title", "").strip()
    units    = table.get("units", "").strip()
    cells    = table.get("cells") or []
    headers  = table.get("headers", [])
    rows     = table.get("rows", [])

    units_note = f" ({units})" if units else ""
    label = title or "Table"
    header_line = f"[TABLE — Page {page_num}, {label}{units_note}]"

    if cells:
        return _render_cells(header_line, cells, max_rows)

    # Fallback when ``cells`` is empty: render the header-keyed dict view
    # produced by ``table_engine.models.table_data.compute_rows_keyed``.
    # Same robustness benefit as ``cells`` (each value is paired with its
    # column name) without depending on cells_builder having run.
    rows_keyed = table.get("rows_keyed") or []
    if rows_keyed:
        return _render_rows_keyed(header_line, rows_keyed, max_rows)

    if not headers and not rows:
        return f"{header_line}\n(empty table)"

    return _render_grid(header_line, headers, rows, max_rows)


def _render_cells(header_line: str, cells: list[dict], max_rows: int) -> str:
    """Render the ``cells`` list as one fact per line."""
    lines: list[str] = [header_line]
    # Cap the total number of facts so a giant table doesn't blow the budget.
    # max_rows * 12 columns is a generous ceiling; the assembler still applies
    # a token-budget cap on top of this.
    cap = max(max_rows, 1) * 12
    seen = 0
    last_row_label: str | None = None
    for fact in cells:
        if seen >= cap:
            lines.append(f"(... {len(cells) - seen} more facts)")
            break
        row_label = str(fact.get("row_label", "")).strip()
        col_header = str(fact.get("column_header", "")).strip()
        value = str(fact.get("value", "")).strip()
        units = str(fact.get("units", "")).strip()
        if not value:
            continue
        # Group by row label for readability — blank line between row groups.
        if last_row_label is not None and row_label != last_row_label:
            lines.append("")
        last_row_label = row_label
        unit_suffix = f" {units}" if units else ""
        lines.append(f"- {row_label} | {col_header} = {value}{unit_suffix}")
        seen += 1
    return "\n".join(lines)


def _render_rows_keyed(header_line: str, rows_keyed: list[dict],
                       max_rows: int) -> str:
    """Render header-keyed row dicts as one labelled line per row."""
    lines: list[str] = [header_line]
    for row in rows_keyed[:max_rows]:
        pairs = [
            f"{str(k).strip()}: {str(v).strip()}"
            for k, v in row.items()
            if str(v).strip()
        ]
        if pairs:
            lines.append("- " + " | ".join(pairs))
    if len(rows_keyed) > max_rows:
        lines.append(f"(... {len(rows_keyed) - max_rows} more rows)")
    return "\n".join(lines)


def _render_grid(header_line: str, headers: list[str], rows: list[list[str]],
                 max_rows: int) -> str:
    """Legacy markdown grid renderer for tables without ``cells``."""
    lines: list[str] = [header_line]
    if headers:
        col_count = len(headers)
        widths = [max(4, len(str(h))) for h in headers]
        for row in rows[:max_rows]:
            for i, cell in enumerate(row[:col_count]):
                widths[i] = max(widths[i], len(str(cell)))

        def fmt_row(cells: list) -> str:
            padded = []
            for i, cell in enumerate(cells[:col_count]):
                w = widths[i] if i < len(widths) else 6
                padded.append(str(cell).ljust(w))
            for i in range(len(cells), col_count):
                padded.append(" " * widths[i])
            return "| " + " | ".join(padded) + " |"

        lines.append(fmt_row(headers))
        lines.append("| " + " | ".join("-" * w for w in widths) + " |")
        for row in rows[:max_rows]:
            lines.append(fmt_row(row))
        if len(rows) > max_rows:
            lines.append(f"(... {len(rows) - max_rows} more rows)")
    else:
        for row in rows[:max_rows]:
            lines.append("  " + "  |  ".join(str(c) for c in row))
        if len(rows) > max_rows:
            lines.append(f"(... {len(rows) - max_rows} more rows)")
    return "\n".join(lines)


def tables_to_context(
    tables: list[dict],
    budget: int,
) -> tuple[str, int]:
    """Serialize a list of tables within a character budget.

    Args:
        tables: List of ExtractedTable.to_dict() dicts.
        budget: Maximum total characters allowed.

    Returns:
        (markdown_block, chars_used) where chars_used ≤ budget.
    """
    if not tables:
        return "", 0

    blocks: list[str] = []
    used = 0
    count = 0

    for table in tables[: config.MAX_TABLES_IN_CONTEXT]:
        md = table_to_markdown(table)
        if used + len(md) > budget:
            break
        blocks.append(md)
        used += len(md) + 2  # +2 for separator newlines
        count += 1

    return "\n\n".join(blocks), used
