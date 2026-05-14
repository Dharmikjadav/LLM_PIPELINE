"""
Parse LiteParse-produced JSON into our internal ``LiteParsePage`` shape.

LiteParse's JSON schema has drifted across minor versions:

  - v1.x uses ``items[]`` with ``type`` and ``bbox``.
  - Some versions emit ``blocks[]`` or ``elements[]``.
  - Tables may be on the same level OR inside a nested ``tables[]``.

We tolerate every shape we've documented by trying field names in
order of preference. Anything we don't recognise lands in
``LiteParseBlock.extras`` rather than being lost.

Public API
──────────
  - ``parse_page_file(path) -> LiteParsePage``
  - ``parse_page_dict(d)   -> LiteParsePage``
  - ``parse_result(result) -> dict[int, LiteParsePage]``  helper over a
                                                          LiteParseResult.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Any

from liteparse_engine.models import (
    LiteParseBlock,
    LiteParseKind,
    LiteParsePage,
    LiteParseTable,
)
from liteparse_engine.runner import LiteParseResult


# ── Field-name candidates (try in order) ─────────────────────────────────────
# v1.5.3 uses ``textItems`` (each item is a positioned text fragment with
# bbox + font info); earlier-or-future versions might emit ``blocks`` or
# ``items``. Order matters — we prefer the v1.5.3 key when present.
_BLOCKS_KEYS    = ("textItems", "blocks", "items", "elements", "regions", "content")
_TABLES_KEYS    = ("tables", "structured_tables")
_FIGURES_KEYS   = ("figures", "images", "pictures")
_BBOX_KEYS      = ("bbox", "box", "rect", "bounding_box")
_TEXT_KEYS      = ("text", "content", "value", "raw_text")
_KIND_KEYS      = ("kind", "type", "category", "label")
_CONFIDENCE_KEYS = ("confidence", "score", "conf")
_PAGE_KEYS      = ("page", "page_number", "pageNum", "page_no", "index")
_PAGE_SIZE_KEYS = ("page_size", "size", "dimensions", "pageSize")
_HEADERS_KEYS   = ("headers", "header", "head", "column_headers")
_ROWS_KEYS      = ("rows", "data", "body", "cells_grid")
_CELLS_KEYS     = ("cells", "cell_list")


# ── Kind normalisation ───────────────────────────────────────────────────────

_KIND_ALIASES: dict[str, str] = {
    # text-family
    "text":         LiteParseKind.TEXT,
    "paragraph":    LiteParseKind.TEXT,
    "p":            LiteParseKind.TEXT,
    "body":         LiteParseKind.TEXT,
    "plain":        LiteParseKind.TEXT,
    # heading-family
    "heading":      LiteParseKind.HEADING,
    "title":        LiteParseKind.TITLE,
    "subtitle":     LiteParseKind.HEADING,
    "h1":           LiteParseKind.HEADING,
    "h2":           LiteParseKind.HEADING,
    "h3":           LiteParseKind.HEADING,
    # list
    "list":         LiteParseKind.LIST,
    "list_item":    LiteParseKind.LIST,
    "bullet":       LiteParseKind.LIST,
    # table
    "table":        LiteParseKind.TABLE,
    # figure-family
    "figure":       LiteParseKind.FIGURE,
    "image":        LiteParseKind.FIGURE,
    "picture":      LiteParseKind.FIGURE,
    "chart":        LiteParseKind.CHART,
    "graph":        LiteParseKind.CHART,
    "plot":         LiteParseKind.CHART,
    # caption / footnote
    "caption":      LiteParseKind.CAPTION,
    "footnote":     LiteParseKind.FOOTNOTE,
    "note":         LiteParseKind.FOOTNOTE,
    # running content
    "header":       LiteParseKind.HEADER,
    "footer":       LiteParseKind.FOOTER,
    "page_header":  LiteParseKind.HEADER,
    "page_footer":  LiteParseKind.FOOTER,
    "running":      LiteParseKind.HEADER,
}


def _normalise_kind(value: Any) -> str:
    s = str(value or "").strip().lower()
    if not s:
        return LiteParseKind.UNKNOWN
    return _KIND_ALIASES.get(s, LiteParseKind.UNKNOWN)


# ── Generic field helpers ────────────────────────────────────────────────────

def _first(obj: dict, keys, default=None):
    for k in keys:
        if k in obj and obj[k] not in (None, ""):
            return obj[k]
    return default


def _coerce_bbox(value: Any) -> list[float]:
    """LiteParse may emit bboxes as [x0,y0,x1,y1] OR
    {"x":...,"y":...,"width":...,"height":...} OR
    {"x0":..., ...} OR {"x1": ..., "y1": ..., "x2": ..., "y2": ...}
    (v1.5.3 boundingBoxes shape)."""
    if isinstance(value, list) and len(value) >= 4:
        try:
            return [float(value[i]) for i in range(4)]
        except (TypeError, ValueError):
            return [0.0, 0.0, 0.0, 0.0]
    if isinstance(value, dict):
        if all(k in value for k in ("x0", "y0", "x1", "y1")):
            return [float(value["x0"]), float(value["y0"]),
                    float(value["x1"]), float(value["y1"])]
        if all(k in value for k in ("x1", "y1", "x2", "y2")):
            # v1.5.3 boundingBoxes shape.
            return [float(value["x1"]), float(value["y1"]),
                    float(value["x2"]), float(value["y2"])]
        if all(k in value for k in ("x", "y", "width", "height")):
            x, y, w, h = (float(value["x"]), float(value["y"]),
                          float(value["width"]), float(value["height"]))
            return [x, y, x + w, y + h]
    return [0.0, 0.0, 0.0, 0.0]


def _coerce_page_size(value: Any) -> list[float]:
    if isinstance(value, list) and len(value) >= 2:
        try:
            return [float(value[0]), float(value[1])]
        except (TypeError, ValueError):
            return [0.0, 0.0]
    if isinstance(value, dict):
        for w_key, h_key in (("width", "height"), ("w", "h")):
            if w_key in value and h_key in value:
                return [float(value[w_key]), float(value[h_key])]
    return [0.0, 0.0]


# ── Block-level parser ───────────────────────────────────────────────────────

def _parse_block(d: dict, idx: int) -> LiteParseBlock:
    raw_kind = _first(d, _KIND_KEYS)
    kind  = _normalise_kind(raw_kind)
    # v1.5.3 textItems have no kind field; everything is positioned text.
    # When the source dict lacks any classification AND carries text,
    # default to TEXT instead of UNKNOWN so downstream consumers
    # (vision_gate's total_text_chars, block_index) treat it correctly.
    if kind == LiteParseKind.UNKNOWN and raw_kind is None \
            and _first(d, _TEXT_KEYS, "") :
        kind = LiteParseKind.TEXT
    # v1.5.3 textItems carry the bbox as flat ``x, y, width, height``
    # keys at the dict's top level — not under a ``bbox`` field. Try
    # the documented BBOX_KEYS first, and fall back to interpreting
    # the whole dict via ``_coerce_bbox`` (which recognises the
    # ``{x, y, width, height}`` shape).
    raw_bbox = _first(d, _BBOX_KEYS)
    if raw_bbox is None and all(k in d for k in ("x", "y", "width", "height")):
        raw_bbox = {k: d[k] for k in ("x", "y", "width", "height")}
    bbox  = _coerce_bbox(raw_bbox)
    text  = str(_first(d, _TEXT_KEYS, "") or "").strip()
    conf  = float(_first(d, _CONFIDENCE_KEYS, 0.0) or 0.0)
    bid   = str(d.get("id") or d.get("block_id") or f"b{idx:04d}")
    # Stash any unrecognised fields for diagnostics.
    used  = (set(_BBOX_KEYS) | set(_TEXT_KEYS) | set(_KIND_KEYS)
              | set(_CONFIDENCE_KEYS)
              | {"id", "block_id", "x", "y", "width", "height"})
    extras = {k: v for k, v in d.items() if k not in used}
    return LiteParseBlock(
        kind       = kind,
        bbox       = bbox,
        text       = text,
        confidence = conf,
        block_id   = bid,
        extras     = extras,
    )


# ── Table-level parser ───────────────────────────────────────────────────────

def _parse_table(d: dict, idx: int) -> LiteParseTable:
    bbox    = _coerce_bbox(_first(d, _BBOX_KEYS))
    title   = str(d.get("title") or d.get("caption") or "")
    headers = [str(h) for h in (_first(d, _HEADERS_KEYS, []) or [])]
    rows_raw = _first(d, _ROWS_KEYS, []) or []
    rows: list[list[str]] = []
    rows_keyed: list[dict[str, str]] = []
    for r in rows_raw:
        if isinstance(r, dict):
            # Already keyed.
            rows_keyed.append({str(k): str(v) for k, v in r.items()})
            if headers:
                rows.append([str(r.get(h, "")) for h in headers])
            else:
                rows.append([str(v) for v in r.values()])
        elif isinstance(r, list):
            row = [str(c) for c in r]
            rows.append(row)
            if headers and len(headers) >= len(row):
                rows_keyed.append(
                    {h: row[i] if i < len(row) else "" for i, h in enumerate(headers)}
                )
    cells_raw = _first(d, _CELLS_KEYS, []) or []
    cells = [dict(c) for c in cells_raw if isinstance(c, dict)]
    conf  = float(_first(d, _CONFIDENCE_KEYS, 0.0) or 0.0)
    tid   = str(d.get("id") or d.get("table_id") or f"t{idx:03d}")
    used  = (set(_BBOX_KEYS) | set(_HEADERS_KEYS) | set(_ROWS_KEYS)
              | set(_CELLS_KEYS) | set(_CONFIDENCE_KEYS)
              | {"title", "caption", "id", "table_id"})
    extras = {k: v for k, v in d.items() if k not in used}
    return LiteParseTable(
        bbox       = bbox,
        title      = title.strip(),
        headers    = headers,
        rows       = rows,
        rows_keyed = rows_keyed,
        cells      = cells,
        confidence = conf,
        table_id   = tid,
        extras     = extras,
    )


# ── Page-level parser ────────────────────────────────────────────────────────

def parse_page_dict(d: dict) -> LiteParsePage:
    """Parse a single page's dict (already loaded from JSON)."""
    page_num   = int(_first(d, _PAGE_KEYS, 0) or 0)
    # v1.5.3 emits ``width`` and ``height`` at the top level of each
    # page; older versions use ``page_size`` / ``dimensions`` /
    # ``pageSize``. Try the standard keys first, fall back to the
    # v1.5.3 flat shape.
    page_size  = _coerce_page_size(_first(d, _PAGE_SIZE_KEYS, []))
    if page_size == [0.0, 0.0] and "width" in d and "height" in d:
        try:
            page_size = [float(d["width"]), float(d["height"])]
        except (TypeError, ValueError):
            page_size = [0.0, 0.0]

    # Blocks. Try the documented keys in order.
    blocks_raw = _first(d, _BLOCKS_KEYS, []) or []
    blocks: list[LiteParseBlock] = []
    for i, b in enumerate(blocks_raw):
        if isinstance(b, dict):
            blocks.append(_parse_block(b, i))

    # Tables — may be inline as blocks OR in a parallel array.
    tables_raw = _first(d, _TABLES_KEYS, []) or []
    tables: list[LiteParseTable] = []
    for i, t in enumerate(tables_raw):
        if isinstance(t, dict):
            tables.append(_parse_table(t, i))
    # Also harvest TABLE-kind blocks (some versions inline tables in blocks).
    for b in blocks:
        if b.kind == LiteParseKind.TABLE and b.extras.get("table"):
            try:
                tables.append(_parse_table(b.extras["table"], len(tables)))
            except Exception:
                pass

    # Figures — may be parallel array OR inline as FIGURE/CHART blocks.
    figures_raw = _first(d, _FIGURES_KEYS, []) or []
    figures: list[LiteParseBlock] = []
    for i, f in enumerate(figures_raw):
        if isinstance(f, dict):
            figures.append(_parse_block(f, i))
    figures.extend(
        b for b in blocks
        if b.kind in (LiteParseKind.FIGURE, LiteParseKind.CHART)
    )

    avg_conf = (
        sum(b.confidence for b in blocks) / len(blocks)
        if blocks else 0.0
    )

    return LiteParsePage(
        page           = page_num,
        page_size      = page_size,
        blocks         = blocks,
        tables         = tables,
        figures        = figures,
        avg_confidence = avg_conf,
        elapsed_sec    = float(d.get("elapsed_sec", 0.0) or 0.0),
        extras         = {
            k: v for k, v in d.items()
            if k not in (set(_BLOCKS_KEYS) | set(_TABLES_KEYS)
                          | set(_FIGURES_KEYS) | set(_PAGE_KEYS)
                          | set(_PAGE_SIZE_KEYS) | {"elapsed_sec"})
        },
    )


def parse_page_file(path: str) -> LiteParsePage | None:
    """Load + parse a single page JSON. Returns None on read failure."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception as exc:
        warnings.warn(f"[liteparse/parser] {path}: {exc}")
        return None
    if not isinstance(d, dict):
        return None
    return parse_page_dict(d)


def parse_result(result: LiteParseResult) -> dict[int, LiteParsePage]:
    """Walk every page file in a LiteParseResult and return a page-keyed map.

    Pages that fail to parse are silently skipped — the caller checks
    the returned dict's keys to know what's available.
    """
    out: dict[int, LiteParsePage] = {}
    if not result.ok():
        return out
    for page_num, path in result.page_files.items():
        page = parse_page_file(path)
        if page is None:
            continue
        # Override the page number in case the file didn't have it.
        if page.page == 0:
            page.page = page_num
        out[page_num] = page
    return out


__all__ = [
    "parse_page_file",
    "parse_page_dict",
    "parse_result",
]
