"""
Build the block-level index from the existing pipeline outputs.

The builder is read-only: it consumes the already-produced JSON
artifacts and writes a new layer of blocks. Nothing else in the
pipeline depends on this layer — block_index is additive.

Inputs (any subset may be present)
──────────────────────────────────
  - ``<output>/regions/page_NNN.json``          region_router output
    (preferred — already contains coordinate-aware regions with
    structured content and reading-order metadata).

  - ``tree_index/output/tree_index.json``       hierarchical section tree
    (used to derive ``section_id`` and ``section_path`` per block).

  - ``<output>/json/page_NNN.json``             pdf_parser per-page JSON
    (fallback when no regions/ exists — text + tables + headings).

  - ``table_engine/output/json/tbl_p*.json``    extracted tables
    (used to enrich TABLE blocks with full headers / rows).

  - ``vision_engine/output/json/img_p*.json``   chart / figure analyses
    (used to enrich CHART blocks with summary / key_values).

Output
──────
  - ``<block_index_out>/blocks.json``            flat list of every block
  - ``<block_index_out>/by_page/page_NNN.json``  per-page blocks
  - ``<block_index_out>/headings.json``          {heading_text → block_id}
  - ``<block_index_out>/sections.json``          {section_id → block_ids}

Algorithm
─────────
1. Load the tree_index to build a (page → section_id, section_path)
   resolver. The resolver gives every block its hierarchy context.
2. Iterate over pages in page order:
   2a. If regions/page_NNN.json exists, use its regions as the block
       skeleton (one block per region). Structured content for tables
       comes from extras.source_path → tables/, charts from extras.
       source_path → vision_engine/.
   2b. Otherwise, synthesize blocks from pdf_parser/page_NNN.json:
       layout.blocks for text/heading, table_engine for tables,
       vision_engine for charts.
3. Detect headings: explicit (region_type == HEADING) OR fallback
   (text block matching ``HEADING_MAX_WORDS`` + leading row of a
   tree_index section's start_page).
4. Stamp each block with section_id + section_path + hierarchy_level.
5. Derive the ``text`` view and emit the canonical JSON.

The builder never throws on missing inputs — a missing tree_index just
means every block has ``section_id = None``; a missing regions/ falls
back to the pdf_parser layout extractor's output.
"""

from __future__ import annotations

import glob
import json
import os
import re
import warnings
from dataclasses import dataclass
from typing import Any

from block_index import config
from block_index.models import Block, BlockType


# ── Section resolver from tree_index ─────────────────────────────────────────

@dataclass
class _SectionNode:
    node_id:    str
    title:      str
    level:      int                       # 1-based hierarchy depth
    start_page: int
    end_page:   int
    path:       list[str]                 # ancestor titles outermost first


class SectionResolver:
    """Resolve (page_number, optional bbox) → section_id + section_path.

    Built once from tree_index.json; queried per-block by the builder.
    The "deepest" matching node wins so a block on a nested section
    gets the leaf section_id, not just the chapter.
    """

    def __init__(self, tree_path: str | None = None) -> None:
        self._nodes: list[_SectionNode] = []
        self._by_id: dict[str, _SectionNode] = {}
        if tree_path and os.path.isfile(tree_path):
            self._load(tree_path)

    def _load(self, tree_path: str) -> None:
        try:
            with open(tree_path, encoding="utf-8") as f:
                tree = json.load(f)
        except Exception as exc:
            warnings.warn(f"[block_index] tree_index load failed: {exc}")
            return

        def _walk(children: list[dict[str, Any]], level: int,
                   path: list[str]) -> None:
            for c in children:
                node_id = str(c.get("node_id") or "")
                title   = (c.get("title") or "").strip()
                sp = int(c.get("start_page") or 0)
                ep = int(c.get("end_page") or sp)
                node = _SectionNode(
                    node_id=node_id, title=title, level=level,
                    start_page=sp, end_page=ep,
                    path=path + ([title] if title else []),
                )
                if node_id:
                    self._nodes.append(node)
                    self._by_id[node_id] = node
                _walk(c.get("children", []) or [], level + 1,
                      path + ([title] if title else []))

        _walk(tree.get("children", []) or [], 1, [])

    def resolve(self, page: int) -> _SectionNode | None:
        """Return the deepest node whose range covers ``page``.

        Section ranges are inclusive on both ends. When two nodes cover
        the same page (a chapter and its leaf section), the deeper one
        wins because we sort by ``level`` descending.
        """
        candidates = [n for n in self._nodes
                       if n.start_page <= page <= n.end_page]
        if not candidates:
            return None
        candidates.sort(key=lambda n: (-n.level, n.start_page))
        return candidates[0]


# ── Builder ──────────────────────────────────────────────────────────────────

class BlockIndexBuilder:
    """Synthesize block_index from the pipeline's existing outputs."""

    def __init__(
        self,
        pages_dir:   str | None = None,
        tables_dir:  str | None = None,
        vision_dir:  str | None = None,
        regions_dir: str | None = None,
        tree_path:   str | None = None,
        doc_id:      str | None = None,
        output_dir:  str | None = None,
        verbose:     bool = False,
    ) -> None:
        self.pages_dir   = pages_dir
        self.tables_dir  = tables_dir
        self.vision_dir  = vision_dir
        self.regions_dir = regions_dir
        self.tree_path   = tree_path
        self.doc_id      = doc_id
        self.output_dir  = output_dir or config.output_dir()
        self.verbose     = verbose
        self.resolver    = SectionResolver(tree_path)

    # ── Top-level ────────────────────────────────────────────────────────────

    def build(self) -> list[Block]:
        pages = self._discover_pages()
        if self.verbose:
            print(f"[block_index] discovered {len(pages)} page(s)")

        all_blocks: list[Block] = []
        for page_num in pages:
            blocks = self._build_page(page_num)
            all_blocks.extend(blocks)
        # Promote tree_index leading-row blocks to HEADING when they sit
        # at the start of a section's range and look like a heading.
        self._promote_headings(all_blocks)

        # Persist.
        self._persist(all_blocks)
        if self.verbose:
            print(f"[block_index] wrote {len(all_blocks)} block(s) -> "
                  f"{self.output_dir}/")
        return all_blocks

    # ── Page discovery ───────────────────────────────────────────────────────

    def _discover_pages(self) -> list[int]:
        """List 1-based page numbers covered by any input artifact."""
        pages: set[int] = set()
        for d in (self.regions_dir, self.pages_dir):
            if not d:
                continue
            for path in glob.glob(os.path.join(d, "*page_*.json")):
                m = re.search(r"page_(\d+)\.json$", os.path.basename(path))
                if m:
                    pages.add(int(m.group(1)))
            for path in glob.glob(os.path.join(d, "json", "page_*.json")):
                m = re.search(r"page_(\d+)\.json$", os.path.basename(path))
                if m:
                    pages.add(int(m.group(1)))
        return sorted(pages)

    # ── Per-page build ───────────────────────────────────────────────────────

    def _build_page(self, page_num: int) -> list[Block]:
        # Prefer region_router output (richer, already coordinate-aware).
        regions_blocks = self._blocks_from_regions(page_num)
        if regions_blocks:
            return regions_blocks
        # Fallback: synthesize from pdf_parser layout + table_engine + vision_engine.
        return self._blocks_from_legacy(page_num)

    def _blocks_from_regions(self, page_num: int) -> list[Block]:
        if not self.regions_dir:
            return []
        path = os.path.join(
            self.regions_dir, f"page_{page_num:03d}.json",
        )
        if not os.path.isfile(path):
            return []
        try:
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            warnings.warn(f"[block_index] regions {path}: {exc}")
            return []

        page_size = list(payload.get("page_size", [0, 0]))
        section = self.resolver.resolve(page_num)
        section_id   = section.node_id if section else None
        section_path = list(section.path) if section else []
        hier_level   = section.level if section else 0

        blocks: list[Block] = []
        for i, r in enumerate(payload.get("regions", []) or []):
            rtype     = str(r.get("region_type") or "unknown")
            block_type = _region_type_to_block_type(rtype)
            content   = dict(r.get("content") or {})
            bbox      = [float(x) for x in r.get("bbox", [0, 0, 0, 0])]
            block = Block(
                block_id        = self._make_block_id(page_num, i),
                doc_id          = self.doc_id,
                page            = page_num,
                block_type      = block_type,
                bbox            = bbox,
                page_size       = page_size,
                column          = int(r.get("column", 0)),
                reading_order   = int(r.get("reading_order", -1)),
                content         = content,
                hierarchy_level = hier_level,
                section_id      = section_id,
                section_path    = section_path,
                confidence      = float(r.get("confidence", 0.0)),
                detector        = r.get("detector"),
                provider        = r.get("provider"),
                ocr_metadata    = _extract_ocr_metadata(content),
                layout_metadata = _extract_layout_metadata(r, content),
                extras          = dict(r.get("extras") or {}),
            )
            block.text = block.derive_text()
            block.semantic_labels = _derive_semantic_labels(block)
            if block.block_type == BlockType.HEADING:
                block.heading_text = block.text.strip()[:200]
            blocks.append(block)
        return blocks

    def _blocks_from_legacy(self, page_num: int) -> list[Block]:
        """Build blocks from pdf_parser + table_engine + vision_engine.

        Used when no region_router output is present.
        """
        if not self.pages_dir:
            return []
        page_json = os.path.join(
            self.pages_dir, "json", f"page_{page_num:03d}.json",
        )
        if not os.path.isfile(page_json):
            return []
        try:
            with open(page_json, encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            warnings.warn(f"[block_index] page {page_num}: {exc}")
            return []

        section = self.resolver.resolve(page_num)
        section_id   = section.node_id if section else None
        section_path = list(section.path) if section else []
        hier_level   = section.level if section else 0
        page_size    = [float(payload.get("page_width", 0.0)),
                        float(payload.get("page_height", 0.0))]

        blocks: list[Block] = []
        idx = 0

        # 1. Layout blocks (text / heading) from pdf_parser layout extractor.
        layout = payload.get("layout") or {}
        for lb in layout.get("blocks", []) or []:
            bt = lb.get("block_type") or "text"
            block_type = BlockType.HEADING if "heading" in str(bt).lower() \
                         else BlockType.TEXT
            text = (lb.get("text") or "").strip()
            if not text:
                continue
            bbox = [float(x) for x in lb.get("bbox", [0, 0, 0, 0])]
            block = Block(
                block_id        = self._make_block_id(page_num, idx),
                doc_id          = self.doc_id,
                page            = page_num,
                block_type      = block_type,
                bbox            = bbox,
                page_size       = page_size,
                column          = int(lb.get("column", 0)),
                reading_order   = int(lb.get("reading_order", -1)),
                content         = {"lines": [{"bbox": bbox, "text": text,
                                                "words": []}],
                                    "char_count": len(text)},
                hierarchy_level = hier_level,
                section_id      = section_id,
                section_path    = section_path,
                confidence      = 0.9,
                provider        = "pdf_parser",
                detector        = "pdf_parser_layout",
                layout_metadata = {"column": int(lb.get("column", 0)),
                                    "from_legacy_layout": True},
            )
            block.text = text
            if block_type == BlockType.HEADING:
                block.heading_text = text[:200]
            block.semantic_labels = _derive_semantic_labels(block)
            blocks.append(block)
            idx += 1

        # 2. Tables from table_engine JSON for this page.
        for table_payload in self._load_tables_for_page(page_num):
            tbbox = [float(x) for x in table_payload.get("bbox", [0, 0, 0, 0])]
            block = Block(
                block_id        = self._make_block_id(page_num, idx),
                doc_id          = self.doc_id,
                page            = page_num,
                block_type      = BlockType.TABLE,
                bbox            = tbbox,
                page_size       = page_size,
                content         = table_payload,
                hierarchy_level = hier_level,
                section_id      = section_id,
                section_path    = section_path,
                confidence      = float(table_payload.get("confidence", 0.7)),
                provider        = table_payload.get("extraction_method")
                                    or "table_engine",
                detector        = "table_engine",
                layout_metadata = {
                    "col_count": (table_payload.get("metadata") or {}).get(
                        "col_count"),
                    "row_count": (table_payload.get("metadata") or {}).get(
                        "row_count"),
                },
            )
            block.text = block.derive_text()
            block.semantic_labels = _derive_semantic_labels(block)
            blocks.append(block)
            idx += 1

        # 3. Charts / figures from vision_engine.
        for img_payload in self._load_images_for_page(page_num):
            ibbox = [float(x) for x in img_payload.get("bbox", [0, 0, 0, 0])]
            vt    = (img_payload.get("visual_type") or "").lower()
            block_type = BlockType.CHART
            if "diagram" in vt or "flow" in vt:
                block_type = BlockType.DIAGRAM
            elif "photo" in vt or "logo" in vt:
                block_type = BlockType.FIGURE
            block = Block(
                block_id        = self._make_block_id(page_num, idx),
                doc_id          = self.doc_id,
                page            = page_num,
                block_type      = block_type,
                bbox            = ibbox,
                page_size       = page_size,
                content         = img_payload,
                hierarchy_level = hier_level,
                section_id      = section_id,
                section_path    = section_path,
                confidence      = float(img_payload.get("confidence", 0.6)),
                provider        = "vision_engine",
                detector        = "vision_engine",
                layout_metadata = {"visual_type": vt},
            )
            block.text = block.derive_text()
            block.semantic_labels = _derive_semantic_labels(block)
            blocks.append(block)
            idx += 1

        # 4. Reading order — preserve from layout if set; otherwise top-to-bottom.
        if any(b.reading_order < 0 for b in blocks):
            blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
            for i, b in enumerate(blocks):
                b.reading_order = i
        return blocks

    # ── Heading promotion ────────────────────────────────────────────────────

    def _promote_headings(self, blocks: list[Block]) -> None:
        """Promote TEXT blocks that look like headings on a section's
        start page.

        Cheap heuristic: the first text-ish block on ``section.start_page``
        with at most ``HEADING_MAX_WORDS`` words and ≤ ``HEADING_MAX_CHARS``
        characters becomes a HEADING block and its text is stamped as
        ``heading_text``. This catches the case where the layout
        detector didn't explicitly emit a HEADING but the tree_index
        knows a section starts here.
        """
        if not blocks:
            return
        # Group by section_id, find the smallest-y block on the section's
        # start_page.
        by_section: dict[str, list[Block]] = {}
        for b in blocks:
            if not b.section_id:
                continue
            by_section.setdefault(b.section_id, []).append(b)
        for section_id, sblocks in by_section.items():
            section = self.resolver._by_id.get(section_id)
            if not section:
                continue
            start_page_blocks = [b for b in sblocks
                                 if b.page == section.start_page]
            text_candidates = [b for b in start_page_blocks
                               if b.block_type == BlockType.TEXT]
            if not text_candidates:
                continue
            text_candidates.sort(key=lambda b: b.bbox[1])
            cand = text_candidates[0]
            if (len(cand.text.split()) <= config.HEADING_MAX_WORDS and
                    len(cand.text) <= config.HEADING_MAX_CHARS):
                cand.block_type   = BlockType.HEADING
                cand.heading_text = cand.text.strip()[:200]
                # Heading-aware semantic labels.
                cand.semantic_labels = sorted(
                    set(cand.semantic_labels) | {"heading", "section_start"}
                )

    # ── Side artifacts ───────────────────────────────────────────────────────

    def _load_tables_for_page(self, page_num: int) -> list[dict[str, Any]]:
        if not self.tables_dir:
            return []
        glob_pat = os.path.join(
            self.tables_dir, "json", f"tbl_p{page_num:03d}_*.json",
        )
        out: list[dict[str, Any]] = []
        for path in sorted(glob.glob(glob_pat)):
            try:
                with open(path, encoding="utf-8") as f:
                    out.append(json.load(f))
            except Exception:
                continue
        return out

    def _load_images_for_page(self, page_num: int) -> list[dict[str, Any]]:
        if not self.vision_dir:
            return []
        glob_pat = os.path.join(
            self.vision_dir, "json", f"img_p{page_num:03d}_*.json",
        )
        out: list[dict[str, Any]] = []
        for path in sorted(glob.glob(glob_pat)):
            try:
                with open(path, encoding="utf-8") as f:
                    out.append(json.load(f))
            except Exception:
                continue
        return out

    def _make_block_id(self, page: int, idx: int) -> str:
        prefix = self.doc_id or "doc"
        return f"{prefix}__p{page:03d}__b{idx:03d}"

    # ── Persistence ──────────────────────────────────────────────────────────

    def _persist(self, blocks: list[Block]) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        by_page_dir = os.path.join(self.output_dir, config.PAGES_DIR_NAME)
        os.makedirs(by_page_dir, exist_ok=True)

        # 1. Flat blocks list.
        flat_path = os.path.join(self.output_dir, config.BLOCKS_JSON_NAME)
        with open(flat_path, "w", encoding="utf-8") as f:
            json.dump({
                "doc_id":      self.doc_id,
                "block_count": len(blocks),
                "blocks":      [b.to_dict() for b in blocks],
            }, f, ensure_ascii=False, indent=config.INDENT_JSON)

        # 2. Per-page index.
        page_groups: dict[int, list[Block]] = {}
        for b in blocks:
            page_groups.setdefault(b.page, []).append(b)
        for page_num, pblocks in page_groups.items():
            ppath = os.path.join(
                by_page_dir, f"page_{page_num:03d}.json",
            )
            with open(ppath, "w", encoding="utf-8") as f:
                json.dump({
                    "page":        page_num,
                    "block_count": len(pblocks),
                    "blocks":      [b.to_dict() for b in pblocks],
                }, f, ensure_ascii=False, indent=config.INDENT_JSON)

        # 3. Heading index: heading_text → list of block_ids.
        headings: dict[str, list[str]] = {}
        for b in blocks:
            if b.block_type == BlockType.HEADING and b.heading_text:
                headings.setdefault(b.heading_text.lower(), []).append(b.block_id)
        with open(
            os.path.join(self.output_dir, config.HEADINGS_INDEX_NAME),
            "w", encoding="utf-8",
        ) as f:
            json.dump(headings, f, ensure_ascii=False, indent=config.INDENT_JSON)

        # 4. Section index: section_id → block_ids.
        sections: dict[str, list[str]] = {}
        for b in blocks:
            if b.section_id:
                sections.setdefault(b.section_id, []).append(b.block_id)
        with open(
            os.path.join(self.output_dir, config.SECTIONS_INDEX_NAME),
            "w", encoding="utf-8",
        ) as f:
            json.dump(sections, f, ensure_ascii=False, indent=config.INDENT_JSON)


# ── Helpers ──────────────────────────────────────────────────────────────────

# Mapping from region_router RegionType strings to BlockType strings.
_REGION_TO_BLOCK: dict[str, str] = {
    "text":             BlockType.TEXT,
    "table_bordered":   BlockType.TABLE,
    "table_borderless": BlockType.TABLE,
    "chart":            BlockType.CHART,
    "diagram":          BlockType.DIAGRAM,
    "figure":           BlockType.FIGURE,
    "form":             BlockType.COMPLEX,
    "header":           BlockType.HEADER,
    "footer":           BlockType.FOOTER,
    "complex":          BlockType.COMPLEX,
}


def _region_type_to_block_type(rtype: str) -> str:
    return _REGION_TO_BLOCK.get(rtype, BlockType.UNKNOWN)


def _extract_ocr_metadata(content: dict[str, Any]) -> dict[str, Any]:
    """Pull OCR fields out of a region's content payload if present."""
    out: dict[str, Any] = {}
    if not isinstance(content, dict):
        return out
    if "engine" in content:
        out["engine"] = content["engine"]
    if "dpi" in content:
        out["dpi"] = content["dpi"]
    if "char_count" in content:
        out["char_count"] = content["char_count"]
    # Compute average line confidence for OCR text blocks.
    lines = content.get("lines") or []
    confs = [float(ln.get("confidence", 0.0)) for ln in lines
             if "confidence" in ln]
    if confs:
        out["avg_line_confidence"] = round(sum(confs) / len(confs), 4)
    if lines:
        out["line_count"] = len(lines)
        word_count = sum(len(ln.get("words", []) or []) for ln in lines)
        if word_count:
            out["word_count"] = word_count
    return out


def _extract_layout_metadata(
    region: dict[str, Any], content: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "reading_order": int(region.get("reading_order", -1)),
        "column":        int(region.get("column", 0)),
    }
    # Table layouts pull extra fields out of their structured content.
    if isinstance(content, dict):
        for key in ("n_rows", "n_cols", "col_count", "row_count",
                     "column_edges", "n_visual_rows", "n_logical_rows",
                     "multi_line_cells"):
            if key in content:
                out[key] = content[key]
            elif "metadata" in content and isinstance(content["metadata"],
                                                       dict):
                if key in content["metadata"]:
                    out[key] = content["metadata"][key]
    return out


def _derive_semantic_labels(block: Block) -> list[str]:
    """Cheap, deterministic labels derived from block type + content.

    Not a substitute for embedding-based semantic search — these are
    coarse-grained filters (e.g. "kpi", "financial", "numeric",
    "heading") that retrievers can use for fast pre-filtering before
    full text search.
    """
    labels: set[str] = set()
    bt = block.block_type
    if bt == BlockType.TABLE:
        labels.add("table")
        if any(_looks_financial(s) for s in block.text.split("\n")[:5]):
            labels.add("financial")
        if any(re.search(r"\d", c) for r in (block.content.get("rows") or [])
                for c in r):
            labels.add("numeric")
    elif bt in (BlockType.CHART, BlockType.DIAGRAM):
        labels.add("visual")
        if (block.content.get("key_values") or []):
            labels.add("kpi")
    elif bt == BlockType.HEADING:
        labels.add("heading")
    elif bt in (BlockType.HEADER, BlockType.FOOTER):
        labels.add("running")
    # Content-based.
    if re.search(r"\d{4}", block.text) and bt == BlockType.TEXT:
        labels.add("dated")
    if re.search(r"₹|\$|€|usd|inr|million|crore|lakh", block.text.lower()):
        labels.add("financial")
    return sorted(labels)


_FINANCIAL_KEYWORDS = (
    "revenue", "income", "profit", "loss", "ebitda", "margin", "cost",
    "expense", "asset", "liability", "equity", "cash flow", "tax",
)


def _looks_financial(text: str) -> bool:
    t = text.lower()
    return any(kw in t for kw in _FINANCIAL_KEYWORDS)


__all__ = ["BlockIndexBuilder", "SectionResolver"]
