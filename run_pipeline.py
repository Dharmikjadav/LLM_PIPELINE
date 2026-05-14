"""
Single-command PDF indexing pipeline for the PageIndex Vectorless RAG system.

Produces everything needed to answer queries with ``query.py``:

    1. pdf_parser         → output/json/page_NNN.json + all_pages.json
                            (text + OCR for scanned pages + tables + embedded images)
    2. table_engine       → table_engine/output/json/tbl_pNNN_*.json
                            (camelot + pdfplumber + OCR fallback for scanned tables)
    3. hierarchy_detector → hierarchy_detector/output/hierarchy.json
                            (LLM-classified headings → document hierarchy)
    4. tree_index         → tree_index/output/tree_index.json
                            (TOC-style tree with per-node summaries)
    5. vision_engine      → vision_engine/output/json/img_pNNN_render.json
                            (auto-detects chart pages and runs the vision model only on them)
    6. page_merger        → output/unified/page_NNN.json
                            (one merged per-page view: text + ocr + tables + images)

Usage
─────
    # Full auto-extraction (matches user spec)
    python run_pipeline.py --pdf_path input.pdf --auto-vision --extract-tables --verbose

    # Minimal (fastest) — skip both the vision pass and the merge
    python run_pipeline.py --pdf_path input.pdf --no-vision --no-merge --verbose

    # Explicit page override (still supported)
    python run_pipeline.py --pdf_path input.pdf --vision-pages 22,23,69 --verbose
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import sys
import time

# ── Fully-offline mode — MUST run before any heavy import ────────────────────
# Sets HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE / litellm telemetry kill / etc.
# so every transitive library (huggingface_hub, transformers, tokenizers,
# datasets, litellm, docling, marker, mineru, paddleocr) refuses to phone
# home. Idempotent — safe to call from any entry point.
from lib.offline_guard import activate_offline_mode  # noqa: E402
activate_offline_mode()

# Dump a C-level traceback to stderr on Windows fast-fail (e.g. native
# PyMuPDF / Ghostscript heap-corruption crashes — STATUS_STACK_BUFFER_OVERRUN
# 0xC0000409). Belt-and-suspenders: api_server.py also sets
# PYTHONFAULTHANDLER=1 in the child env, but this covers direct CLI runs.
faulthandler.enable()

from pdf_parser.parser import PDFParser
from pdf_parser.page_classifier import (
    load_classification, pages_needing, summarize_classification,
)
from table_engine.engine import TableEngine
from hierarchy_detector.detector import HierarchyDetector
from tree_index.indexer import TreeIndexer
from vision_engine.engine import VisionEngine
from pipeline.page_merger import merge_all_pages
from kpi_engine.engine import extract_kpis
from kpi_engine.discovery import discover_and_save
from lib.corpus import (
    DocPaths, build_document_from_outputs, upsert_document, _derive_doc_id,
)
from lib.cache import is_done, mark_done, pdf_signature
from lib.companies import classify_company_from_pages


def _truthy(value: str | bool | None, default: bool) -> bool:
    """Accept --flag, --flag=true/false/yes/no/on/off. Returns default for None."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _liteparse_dir(corpus_root: str) -> str:
    """Single source of truth for the LiteParse cache root.

    Both the pre-parse stage (this file), the vision_gate (which reads
    the cache to decide skip vs. fire), and the region_router's
    LiteParseLayoutDetector consume from this exact path. Bugs 1 and 2
    in the verification plan were caused by these three call sites
    computing the path differently — keep this function as the
    single, file-wide canonical reference.
    """
    return os.path.join(corpus_root, "liteparse_engine")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="run_pipeline",
        description="Build all indices for the PageIndex Vectorless RAG system.",
        epilog=(
            "Performance tip: vision parallelism requires Ollama's server to "
            "accept concurrent requests. Set OLLAMA_NUM_PARALLEL=4 in the "
            "environment that launches `ollama serve` — without it, "
            "client-side worker threads queue server-side and you get no "
            "speedup. Per-stage timings are written to "
            "logs/timing_<doc_id>.json after each run."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--pdf_path", required=True, help="Path to the input PDF.")
    ap.add_argument("--output", default="output", help="pdf_parser output dir.")
    ap.add_argument("--corpus-dir", default=None,
                    help="Multi-doc mode. When set, all outputs go to "
                         "<corpus-dir>/<doc-id>/... and the corpus index is "
                         "updated. Single-doc legacy paths (--output / "
                         "tree_index/output / etc.) are used when omitted.")
    ap.add_argument("--doc-id", default=None,
                    help="Slug for this document inside the corpus (default: "
                         "derived from the PDF filename).")
    ap.add_argument("--text-model", default="qwen2.5:3b",
                    help="Ollama text model for indexing stages — hierarchy "
                         "detection and tree-node summaries (default: "
                         "qwen2.5:3b — small, ~3-5× faster per call than 9B "
                         "models, sufficient for heading classification and "
                         "node summarisation on a 16 GB GPU). The heavy QA "
                         "model is separate at query time (see "
                         "query.py --qa-model). For max-quality indexing on "
                         "a 24 GB+ GPU pass --text-model qwen3.5:9b — note "
                         "the trade-off is ~2 hours on a 300-page PDF.")
    ap.add_argument("--vision-model", default="qwen2.5vl:3b",
                    help="Ollama vision model (default: qwen2.5vl:3b — ~11 GB "
                         "footprint, ~9 s/page on a 16 GB GPU, produces "
                         "structured categories JSON suitable for dashboard "
                         "and chart pages). Override with --vision-model "
                         "qwen2.5vl:7b for sharper extraction (~32 s/page on "
                         "16 GB GPU due to CPU spillover at 14 GB load), or "
                         "--vision-model moondream (~3 s/page) for chart-only "
                         "docs where structured KPI extraction isn't needed.")

    # ── User-spec flags ──
    ap.add_argument("--auto-vision", nargs="?", const="true", default=None,
                    help="Auto-detect pages with charts/images; skip pure-text pages. "
                         "Default: ON. Pass --auto-vision=false to disable.")
    ap.add_argument("--enable-ocr", nargs="?", const="true", default=None,
                    help="OCR fallback for scanned (image-only) pages — "
                         "gated by the page classifier's needs_ocr flag, so "
                         "digital pages stay fast. Default: ON. Pass "
                         "--enable-ocr=false to disable.")
    ap.add_argument("--extract-tables", nargs="?", const="true", default=None,
                    help="Run table_engine (camelot + pdfplumber + OCR). Default: ON.")

    # ── Escape hatches ──
    ap.add_argument("--no-vision", action="store_true",
                    help="Skip the vision pass entirely.")
    ap.add_argument("--vision-pages", metavar="LIST",
                    help="Comma-separated 1-based pages to render (overrides --auto-vision).")
    ap.add_argument("--vision-timeout", type=int, default=None,
                    help="Seconds to wait per vision page (default 300). Bump to "
                         "600 if running llava on a slow CPU; lower with moondream.")
    ap.add_argument("--no-tree-summary", action="store_true",
                    help="Skip LLM node summaries in the tree index.")
    ap.add_argument("--no-merge", action="store_true",
                    help="Skip the final output/unified/ merge stage.")
    ap.add_argument("--no-kpis", action="store_true",
                    help="Skip the KPI extraction stage. By default KPIs are "
                         "extracted from pdf_parser + table_engine output to "
                         "kpi_engine/output/json/all_kpis.json.")
    ap.add_argument("--no-sector-discovery", action="store_true",
                    help="Skip the Pass A sector-aware KPI discovery stage. "
                         "By default this scans output/unified/page_NNN.json "
                         "for mentions of the sector's KPI labels / aliases / "
                         "synonyms (driven by company.json from stage 1.5) "
                         "and writes kpi_engine/output/json/discovered_kpis.json.")
    ap.add_argument("--no-relationships", action="store_true",
                    help="Skip the relationship-engine stage. Default: run "
                         "(no LLM, ~5-10s) and write output/relationships.json. "
                         "Cross-page query expansion in query.py reads this "
                         "file when present.")
    ap.add_argument("--use-region-router", action="store_true",
                    help="Run the enterprise layout-detection + region-routing "
                         "layer after vision_engine. Synthesises a per-page "
                         "structured JSON at <output>/regions/page_NNN.json "
                         "preserving region bboxes, reading order, columns, "
                         "and (where available) line + word coordinates. "
                         "Additive — does not alter the existing pdf_parser / "
                         "tree_index / qa_engine paths. See "
                         "region_router/README.md.")
    ap.add_argument("--region-router-detector", default="heuristic",
                    choices=("heuristic", "pp_structure", "doclayout_yolo",
                             "liteparse"),
                    help="Layout detector used by --use-region-router. "
                         "Default 'heuristic' synthesises regions from "
                         "existing extractor outputs (no extra deps). "
                         "'liteparse' uses the LiteParse Node.js CLI "
                         "(requires `npm install -g liteparse` OR the "
                         "LITEPARSE_BIN env var). Other options require "
                         "the matching optional install — see "
                         "region_router/README.md.")
    ap.add_argument("--use-liteparse", action="store_true",
                    help="Use the LiteParse Node.js CLI as the primary "
                         "layout source. Implies --use-region-router with "
                         "detector=liteparse. When the `lit` binary is "
                         "missing, the pipeline falls back to the "
                         "heuristic detector with a warning — flag is "
                         "always safe to leave on. Install: "
                         "`npm install -g liteparse`.")
    ap.add_argument("--liteparse-bin", default=None,
                    help="Absolute path to the `lit` binary. Equivalent "
                         "to setting LITEPARSE_BIN. Useful when "
                         "LiteParse is vendored under node_modules/.bin.")
    ap.add_argument("--use-block-index", action="store_true",
                    help="Build the block-level PageIndex layer "
                         "(block_index/) after every other stage runs. "
                         "Produces blocks.json with full metadata "
                         "(bbox, hierarchy_level, reading_order, "
                         "semantic_labels, ocr/layout metadata) plus "
                         "per-page / heading / section lookups. "
                         "Additive — does not alter existing paths. "
                         "See block_index/README.md.")
    ap.add_argument("--block-index-chunk", action="store_true",
                    help="After building the block index, also write "
                         "block_index/output/chunks.json using the "
                         "layout-aware chunker (respects sections, "
                         "preserves tables, breaks at headings).")
    ap.add_argument("--tree-builder", default="auto",
                    choices=("auto", "toc", "headings"),
                    help="auto (default) = try the TOC-first builder ported from "
                         "VectifyAI/PageIndex, fall back to heading detection; "
                         "toc = force TOC-first; headings = force legacy path.")
    ap.add_argument("--toc-check-pages", type=int, default=None,
                    help="Max pages scanned for the TOC (default 20). Lower = "
                         "fewer LLM calls during tree building.")
    ap.add_argument("--fast-tree", action="store_true",
                    help="Shortcut: reduces --toc-check-pages to 10, turns off "
                         "per-node summaries, and uses the heading-based builder "
                         "as the auto fallback. Useful on slow CPUs.")
    ap.add_argument("--fast-index", action="store_true",
                    help="Master shortcut for low-resource hardware: enables the "
                         "fast page classifier, gates table/vision extraction to "
                         "pages flagged as needing them, uses moondream + heading "
                         "builder, and skips per-node summaries. Aim: 290-page "
                         "PDF in ~45min on a 16GB / 4-core / no-GPU laptop.")
    ap.add_argument("--from-cache", action="store_true",
                    help="Skip any stage whose output _done marker matches the "
                         "current PDF (size + mtime). Lets you resume after a "
                         "failure or re-query without rebuilding.")
    ap.add_argument("--no-classify", action="store_true",
                    help="Disable the fast page classifier (rarely needed; "
                         "everything will run on every page like before).")
    ap.add_argument("--no-classify-company", action="store_true",
                    help="Skip stage 1.5 — the company / sector classifier. "
                         "When enabled (default), the pipeline scans the "
                         "first 5 pages for a known Indian biopharma company "
                         "name and writes <output>/company.json so downstream "
                         "sector-aware KPI extractors know which template to "
                         "apply. Independent of --no-classify (which gates "
                         "the per-page classifier).")
    ap.add_argument("--companies-seed", default=None,
                    help="Override the path to config/companies_seed.json "
                         "(used by stage 1.5).")
    ap.add_argument("--keep-all-images", action="store_true",
                    help="Disable the content-aware image filter; save every "
                         "extracted image (logos, photos, signatures included). "
                         "By default only images with readable text are kept.")
    ap.add_argument("--no-images", action="store_true",
                    help="Skip embedded-image extraction entirely — no PNGs "
                         "saved, no OCR called. Vision engine still analyzes "
                         "charts via rendered pages, so chart data still "
                         "flows through. Use this when you only want text + "
                         "tables + chart data and want zero CPU spent on OCR.")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--ollama-host", default="http://localhost:11434",
                    help="Ollama URL (default: http://localhost:11434).")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="Skip the Ollama-up check at startup. Use when running "
                         "Ollama-free stages only (e.g. pdf_parser + table_engine "
                         "with --no-vision --no-tree-summary --no-kpis).")
    args = ap.parse_args(argv)

    # Apply --fast-index overrides (sets a sane low-resource defaults bundle).
    # Vision: force moondream unconditionally (4× faster than llava on CPU,
    # ~8 s vs ~30 s per page on 16GB hardware). Users who really want llava
    # for sharper output should drop --fast-index and pass --vision-model
    # llava explicitly. The previous gate (only override if user passed
    # None / "" / "llava") meant `--fast-index --vision-model llava:34b`
    # silently kept the heavy model, defeating --fast-index.
    if args.fast_index:
        args.fast_tree = True
        if args.vision_model and args.vision_model != "moondream":
            if args.verbose:
                print(f"[run_pipeline] --fast-index: overriding "
                      f"--vision-model {args.vision_model!r} → 'moondream' "
                      f"(drop --fast-index to keep the heavier model).")
            args.vision_model = "moondream"
        elif not args.vision_model:
            args.vision_model = "moondream"

    # ── Pre-flight: Ollama up + required models pulled ──
    # Without this, the user only finds out Ollama is unreachable 30 minutes
    # into the run, after pdf_parser + table_engine have already finished.
    # Fail fast instead.
    if not args.skip_preflight:
        from lib.preflight import preflight_check
        required = [args.text_model]
        optional = [args.vision_model] if (args.vision_model and not args.no_vision) else []
        ready, msg = preflight_check(args.ollama_host, required, optional_models=optional)
        if not ready:
            print(msg, file=sys.stderr)
            return 1
        if msg and args.verbose:
            print(msg)

    # Apply --fast-tree overrides.
    if args.fast_tree:
        if args.toc_check_pages is None:
            args.toc_check_pages = 10
        args.no_tree_summary = True

    auto_vision     = _truthy(args.auto_vision,    default=True)
    extract_tables  = _truthy(args.extract_tables, default=True)
    do_merge        = not args.no_merge

    # OCR fallback default: ON (only fires when the classifier flags a page
    # as image-only via needs_ocr). Pass --enable-ocr=false to disable.
    enable_ocr = _truthy(args.enable_ocr, default=True)

    # Explicit --vision-pages always wins.
    vision_page_list: list[int] | None = None
    if args.vision_pages:
        try:
            vision_page_list = [int(p.strip()) for p in args.vision_pages.split(",") if p.strip()]
        except ValueError:
            print(f"[ERROR] --vision-pages must be comma-separated integers, got: {args.vision_pages}",
                  file=sys.stderr)
            return 1

    # ── Resolve output paths (corpus mode vs legacy single-doc mode) ─────────
    if args.corpus_dir:
        doc_id   = args.doc_id or _derive_doc_id(args.pdf_path)
        doc_root = f"{args.corpus_dir.rstrip('/').rstrip(chr(92))}/{doc_id}"
        paths = DocPaths.from_root(doc_root)
        pdf_parser_out  = paths.pages_dir
        table_out       = paths.tables_dir
        hierarchy_out   = paths.hierarchy_dir
        tree_out        = paths.root + "/tree_index"
        vision_out      = paths.images_dir
        unified_out     = paths.unified_dir
        kpi_out         = paths.root + "/kpis"
        print(f"[corpus] doc_id={doc_id!r}  root={doc_root}")
    else:
        doc_id          = None
        pdf_parser_out  = args.output
        table_out       = "table_engine/output"
        hierarchy_out   = "hierarchy_detector/output"
        tree_out        = "tree_index/output"
        vision_out      = "vision_engine/output"
        unified_out     = f"{args.output}/unified"
        kpi_out         = "kpi_engine/output"

    # n_stages reflects the count actually printed to the user. The
    # region-router stage is opt-in via --use-region-router, so we only
    # bump the headline count when it'll run.
    # --use-liteparse implies --use-region-router with detector=liteparse.
    # We promote both flags here so the stage-count + downstream branching
    # stay consistent.
    if args.use_liteparse:
        args.use_region_router       = True
        args.region_router_detector  = "liteparse"
    if args.liteparse_bin:
        os.environ["LITEPARSE_BIN"] = args.liteparse_bin

    # n_stages reflects the count printed in the per-stage banner.
    # --use-liteparse adds the new LiteParse pre-parse stage (4b) AND
    # implies --use-region-router (5b), but those are two distinct
    # printed stages — count them independently.
    n_stages = (
        9
        + (1 if args.use_region_router else 0)
        + (1 if args.use_liteparse else 0)
    )
    stage = 0
    pdf_sig = pdf_signature(args.pdf_path)

    # ── Per-stage timing accumulator (written to logs/timing_<doc_id>.json) ──
    _pipeline_start = time.perf_counter()
    _stage_timings: dict[str, float] = {}

    def _mark(name: str, t0: float) -> None:
        _stage_timings[name] = round(time.perf_counter() - t0, 3)

    # ── 1. Parse PDF (text + tables + embedded images; OCR removed) ────────
    stage += 1
    _t0 = time.perf_counter()
    if args.from_cache and is_done(pdf_parser_out, "pdf_parser", pdf_sig):
        print(f"\n[{stage}/{n_stages}] [cached] pdf_parser already done → {pdf_parser_out}/")
    else:
        print(f"\n[{stage}/{n_stages}] Parsing PDF → {pdf_parser_out}/ "
              f"(classify: {'on' if not args.no_classify else 'off'}) ...")
        PDFParser().parse(
            pdf_path=args.pdf_path,
            output_dir=pdf_parser_out,
            verbose=args.verbose,
            classify=not args.no_classify,
            filter_non_text_images=not args.keep_all_images,
            extract_embedded_images=not args.no_images,
            enable_ocr=enable_ocr,
        )
        mark_done(pdf_parser_out, "pdf_parser", pdf_sig)
    _mark("pdf_parser", _t0)

    _t0 = time.perf_counter()
    # ── 1.5. Classify company / sector ────────────────────────────────────────
    # Scan the first ~5 parsed pages for a known Indian biopharma company name
    # and write <output>/company.json. Sector-aware KPI extractors (added in
    # later steps) read this file to pick the right KPI template. No LLM, no
    # network — pure text matching against config/companies_seed.json.
    if not args.no_classify_company:
        try:
            company = classify_company_from_pages(
                pages_dir=pdf_parser_out,
                seed_path=args.companies_seed,
            )
            company_path = f"{pdf_parser_out}/company.json"
            import json as _json
            import os as _os
            _os.makedirs(pdf_parser_out, exist_ok=True)
            with open(company_path, "w", encoding="utf-8") as _fh:
                _json.dump(company.to_dict() if company else None, _fh, indent=2)
            if company:
                print(f"\n[1.5] Company classified: {company.company_id} "
                      f"({company.sector}) → {company_path}")
            else:
                print(f"\n[1.5] No known company matched in the first pages "
                      f"→ {company_path} (null). Sector-aware extraction will "
                      f"be skipped for this document.")
        except Exception as exc:  # noqa: BLE001 — non-fatal pipeline stage
            print(f"[WARN] stage 1.5 (company classifier) failed: {exc}",
                  file=sys.stderr)
    _mark("company_classifier", _t0)

    # ── Load classification (if available) — drives selectivity downstream. ──
    classification = None if args.no_classify else load_classification(pdf_parser_out)
    if classification and args.verbose:
        cls_list = list(classification.values())
        print(f"  page-class summary: {summarize_classification(cls_list)}")

    # ── 2. Dedicated table extraction (camelot + pdfplumber + OCR fallback) ───
    stage += 1
    _t0 = time.perf_counter()
    if not extract_tables:
        print(f"\n[{stage}/{n_stages}] Skipped table_engine (--extract-tables=false).")
    elif args.from_cache and is_done(table_out, "table_engine", pdf_sig):
        print(f"\n[{stage}/{n_stages}] [cached] table_engine already done → {table_out}/")
    else:
        # Decide which pages to run on: classifier-driven, or all pages.
        table_pages: list[int] | None = None
        if classification:
            table_pages = pages_needing(list(classification.values()), "tables")
        if classification and not table_pages:
            print(f"\n[{stage}/{n_stages}] Skipped table_engine — "
                  f"classifier found 0 table pages.")
            mark_done(table_out, "table_engine", pdf_sig)
        else:
            scope = (f"{len(table_pages)} candidate page(s)"
                     if table_pages else "all pages")
            print(f"\n[{stage}/{n_stages}] Extracting tables → {table_out}/  ({scope}) ...")
            try:
                TableEngine().extract(
                    pdf_path=args.pdf_path,
                    output_dir=table_out,
                    pages=table_pages,
                    verbose=args.verbose,
                )
                mark_done(table_out, "table_engine", pdf_sig)
            except Exception as exc:
                print(f"[WARN] table_engine failed: {exc} — continuing with pdf_parser tables only.",
                      file=sys.stderr)
    _mark("table_engine", _t0)

    # ── 3. Hierarchy + tree (TOC-first when possible, headings as fallback) ──
    stage += 1
    _t0 = time.perf_counter()
    tree_built = False

    if args.tree_builder in ("auto", "toc"):
        print(f"\n[{stage}/{n_stages}] Tree (TOC-first via pageindex_core, "
              f"model=ollama/{args.text_model}) ...")
        try:
            TreeIndexer(
                ollama_model=args.text_model,
                summarize=not args.no_tree_summary,
            ).build_from_pdf(
                pdf_path=args.pdf_path,
                output_dir=tree_out,
                include_node_summary=not args.no_tree_summary,
                toc_check_page_num=args.toc_check_pages,
                verbose=args.verbose,
            )
            tree_built = True
        except Exception as exc:
            if args.tree_builder == "toc":
                raise
            import traceback as _tb
            sys.stdout.flush()
            print(
                f"[WARN] TOC-first builder failed "
                f"({type(exc).__name__}: {exc}); falling back to headings.",
                file=sys.stderr,
                flush=True,
            )
            if args.verbose:
                print(_tb.format_exc(), file=sys.stderr, flush=True)

    if not tree_built:
        # Legacy two-step path: hierarchy_detector → tree_index.
        print(f"\n[{stage}/{n_stages}] Detecting hierarchy with {args.text_model} "
              f"(heading-based fallback) ...")
        HierarchyDetector(ollama_model=args.text_model).detect(
            input_path=f"{pdf_parser_out}/json/all_pages.json",
            output_dir=hierarchy_out,
            verbose=args.verbose,
        )
        TreeIndexer(
            ollama_model=args.text_model,
            summarize=not args.no_tree_summary,
        ).build(
            hierarchy_path=f"{hierarchy_out}/hierarchy.json",
            pages_path=f"{pdf_parser_out}/json/all_pages.json",
            output_dir=tree_out,
            verbose=args.verbose,
        )
    _mark("hierarchy_tree", _t0)
    # Stage 4 slot now absorbed into the hierarchy+tree step above.
    stage += 1
    print(f"[{stage}/{n_stages}] Tree index ready → {tree_out}/tree_index.json")

    # ── 4b. LiteParse pre-parse (opt-in via --use-liteparse) ──────────────────
    # Builds the LiteParse on-disk cache BEFORE the vision stage so
    # vision_gate.should_call_vision() can read it and skip pages
    # LiteParse already covered. Without this stage, vision_gate
    # always sees an empty cache and falls through to
    # "no_liteparse_coverage" — defeating the gate's purpose.
    #
    # Region_router (stage 5b) reads from the same cache and re-uses
    # it without re-spawning the Node.js subprocess, thanks to
    # liteparse_engine.runner's per-PDF cache keyed by (size, mtime).
    if args.use_liteparse:
        stage += 1
        _t0 = time.perf_counter()
        print(f"\n[{stage}/{n_stages}] LiteParse pre-parse "
              f"-> {_liteparse_dir(pdf_parser_out)}/cache/ ...")
        try:
            from liteparse_engine import is_available, run_liteparse  # noqa: PLC0415
            if is_available():
                result = run_liteparse(
                    pdf_path=args.pdf_path,
                    output_dir=_liteparse_dir(pdf_parser_out),
                    verbose=args.verbose,
                )
                if not result.ok():
                    print(
                        f"[WARN] liteparse pre-parse {result.status}: "
                        f"{result.error}",
                        file=sys.stderr,
                    )
                elif args.verbose:
                    print(f"    {len(result.page_files)} page(s) cached "
                          f"({'reused cache' if result.cached else 'fresh'})")
            else:
                # Binary missing — the rest of the pipeline still works,
                # but vision_gate will fall back to "no_liteparse_coverage"
                # and region_router will fall back to the heuristic
                # detector. Surface this clearly so an operator can fix
                # the install.
                print("[WARN] LiteParse binary not found "
                      "(install: npm install -g @llamaindex/liteparse). "
                      "vision_gate will not have LiteParse coverage; "
                      "region_router falls back to heuristic detector.",
                      file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 — non-fatal stage
            print(f"[WARN] liteparse pre-parse failed: {exc} -- continuing.",
                  file=sys.stderr)
        _mark("liteparse", _t0)

    # ── 5. Vision pass (auto-detected chart pages, or explicit list) ──────────
    stage += 1
    _t0 = time.perf_counter()
    if args.no_vision:
        print(f"\n[{stage}/{n_stages}] Skipped vision_engine (--no-vision).")
    elif args.from_cache and is_done(vision_out, "vision_engine", pdf_sig):
        print(f"\n[{stage}/{n_stages}] [cached] vision_engine already done → {vision_out}/")
    else:
        # If the classifier produced a "needs_vision" list and the user
        # didn't pass --vision-pages explicitly, use it.
        if classification and vision_page_list is None:
            cls_vision = pages_needing(list(classification.values()), "vision")
            if not cls_vision:
                print(f"\n[{stage}/{n_stages}] Skipped vision_engine — "
                      f"classifier found 0 chart/image pages.")
                mark_done(vision_out, "vision_engine", pdf_sig)
                cls_vision = None       # signal: nothing to do
            else:
                vision_page_list = cls_vision

        # Compute vision timeout once.
        if args.vision_timeout is not None:
            vision_timeout = args.vision_timeout
        elif "moondream" in args.vision_model.lower():
            vision_timeout = 180
        else:
            vision_timeout = 600

        # Decide which path to run (only when there's actual work to do).
        if vision_page_list is not None and len(vision_page_list) > 0:
            engine = VisionEngine(model=args.vision_model, timeout=vision_timeout)
            if args.verbose:
                print(f"  (vision timeout: {vision_timeout}s)")
            print(f"\n[{stage}/{n_stages}] Vision ({args.vision_model}) on "
                  f"{len(vision_page_list)} page(s) ...")
            engine.analyze_pdf_rendered(
                pdf_path=args.pdf_path,
                pages=vision_page_list,
                output_dir=vision_out,
                verbose=args.verbose,
            )
            mark_done(vision_out, "vision_engine", pdf_sig)
        elif vision_page_list is None and auto_vision:
            # No classifier or classifier disabled: fall back to auto-detect
            # via visual_density (still skips text-only pages). Pass the
            # canonical LiteParse cache root so vision_gate finds the
            # cache the pre-parse stage just produced — without this
            # kwarg the gate would default to project-root and miss the
            # corpus-mode cache.
            engine = VisionEngine(model=args.vision_model, timeout=vision_timeout)
            print(f"\n[{stage}/{n_stages}] Vision ({args.vision_model}) — auto-detecting "
                  f"visual pages (skipping textless decorations) ...")
            engine.analyze_pdf_auto(
                pdf_path=args.pdf_path,
                output_dir=vision_out,
                pages_dir=pdf_parser_out,
                verbose=args.verbose,
                liteparse_output_dir=(
                    _liteparse_dir(pdf_parser_out)
                    if args.use_liteparse else None
                ),
            )
            mark_done(vision_out, "vision_engine", pdf_sig)
        elif vision_page_list is None and not auto_vision:
            engine = VisionEngine(model=args.vision_model, timeout=vision_timeout)
            print(f"\n[{stage}/{n_stages}] Vision ({args.vision_model}) on ALL pages "
                  f"(--auto-vision=false) ...")
            engine.analyze_pdf_rendered(
                pdf_path=args.pdf_path,
                output_dir=vision_out,
                verbose=args.verbose,
            )
            mark_done(vision_out, "vision_engine", pdf_sig)
    _mark("vision_engine", _t0)

    # ── 5b. Region routing (opt-in) ───────────────────────────────────────────
    # Runs the new layout-detection + region-routing layer after vision so
    # the heuristic detector can synthesise regions from every upstream
    # artefact already on disk. The layer is purely additive: it writes
    # <output>/regions/page_NNN.json with structured per-region content
    # (text lines with bboxes, tables, charts) and does NOT mutate the
    # existing pdf_parser / table_engine / vision_engine outputs. The
    # tree-build, merge, KPI, and QA stages all continue unchanged.
    if args.use_region_router:
        stage += 1
        _t0 = time.perf_counter()
        print(f"\n[{stage}/{n_stages}] Region routing "
              f"(detector={args.region_router_detector}) → "
              f"{pdf_parser_out}/regions/ ...")
        try:
            from region_router import build_default_router  # noqa: PLC0415
            from region_router.detectors import (             # noqa: PLC0415
                DocLayoutYOLODetector,
                PPStructureLayoutDetector,
            )
            # ``use_liteparse=True`` flips the providers to
            # LiteParseTextProvider / LiteParseTableProvider so the
            # LiteParse-emitted regions don't need a second disk read.
            router = build_default_router(
                output_dir=pdf_parser_out,
                pages_dir=pdf_parser_out,
                tables_dir=table_out,
                vision_dir=vision_out,
                verbose=args.verbose,
                use_liteparse=(
                    args.region_router_detector == "liteparse"
                ),
                # Canonical LiteParse cache path — must match what the
                # pre-parse stage and vision_gate use. Without this the
                # router would default to a slightly different
                # subdirectory and re-spawn `lit parse`.
                liteparse_output_dir=_liteparse_dir(pdf_parser_out),
            )
            if args.region_router_detector == "pp_structure":
                router.detector = PPStructureLayoutDetector()
            elif args.region_router_detector == "doclayout_yolo":
                router.detector = DocLayoutYOLODetector()
            # 'liteparse' is already applied by build_default_router(); 'heuristic' is the default.
            router.process_pdf(args.pdf_path)
        except ImportError as exc:
            # Optional detector deps not installed — surface the install
            # hint and keep the rest of the pipeline going.
            print(f"[WARN] region_router skipped: {exc}", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 — non-fatal stage
            print(f"[WARN] region_router failed: {exc} — continuing.",
                  file=sys.stderr)
        _mark("region_router", _t0)

    # ── 6. Merge everything into <output>/unified/page_NNN.json ───────────────
    stage += 1
    _t0 = time.perf_counter()
    if do_merge:
        print(f"\n[{stage}/{n_stages}] Merging page data → {unified_out}/ ...")
        merge_all_pages(
            pages_dir=pdf_parser_out,
            tables_dir=table_out,
            images_dir=vision_out,
            out_dir=unified_out,
            verbose=args.verbose,
        )
    else:
        print(f"\n[{stage}/{n_stages}] Skipped merge (--no-merge).")
    _mark("page_merger", _t0)

    # ── 7. KPI extraction (heuristic, no LLM) ─────────────────────────────────
    stage += 1
    _t0 = time.perf_counter()
    if args.no_kpis:
        print(f"\n[{stage}/{n_stages}] Skipped kpi_engine (--no-kpis).")
    elif args.from_cache and is_done(kpi_out, "kpi_engine", pdf_sig):
        print(f"\n[{stage}/{n_stages}] [cached] kpi_engine already done → {kpi_out}/")
    else:
        print(f"\n[{stage}/{n_stages}] Extracting KPIs → {kpi_out}/ ...")
        try:
            kpi_doc_id = doc_id or _derive_doc_id(args.pdf_path)
            extract_kpis(
                pages_dir=pdf_parser_out,
                tables_dir=table_out,
                output_dir=kpi_out,
                tree_path=f"{tree_out}/tree_index.json",
                doc_id=kpi_doc_id,
                verbose=args.verbose,
            )
            mark_done(kpi_out, "kpi_engine", pdf_sig)
        except Exception as exc:
            print(f"[WARN] kpi_engine failed: {exc} — continuing.",
                  file=sys.stderr)
    _mark("kpi_engine", _t0)

    # ── 8. Pass A — sector-aware KPI discovery (no LLM) ───────────────────────
    # Scan output/unified/page_NNN.json for mentions of the sector's KPI
    # labels / aliases / synonyms (driven by company.json from stage 1.5)
    # and write kpi_engine/output/json/discovered_kpis.json. Pass B (the
    # rule-first extractor + LLM fallback added in later steps) consumes
    # this candidate list to focus extraction on pages where the KPI is
    # actually mentioned.
    stage += 1
    _t0 = time.perf_counter()
    if args.no_sector_discovery:
        print(f"\n[{stage}/{n_stages}] Skipped sector-aware discovery "
              f"(--no-sector-discovery).")
    elif not do_merge:
        print(f"\n[{stage}/{n_stages}] Skipped sector-aware discovery — "
              f"unified pages were not built (--no-merge).")
    else:
        print(f"\n[{stage}/{n_stages}] Sector-aware KPI discovery → "
              f"{kpi_out}/json/discovered_kpis.json ...")
        try:
            discover_and_save(
                unified_dir=unified_out,
                output_dir=kpi_out,
                pages_dir=pdf_parser_out,
                verbose=args.verbose,
            )
        except Exception as exc:  # noqa: BLE001 — non-fatal stage
            print(f"[WARN] sector discovery failed: {exc} — continuing.",
                  file=sys.stderr)
    _mark("sector_discovery", _t0)

    # ── 9. Relationship engine (no LLM; reads existing artifacts) ──────────
    stage += 1
    _t0 = time.perf_counter()
    if args.no_relationships:
        print(f"\n[{stage}/{n_stages}] Skipped relationship_engine "
              f"(--no-relationships).")
    else:
        rel_out_path = os.path.join(pdf_parser_out, "relationships.json")
        print(f"\n[{stage}/{n_stages}] Building relationship index -> "
              f"{rel_out_path} ...")
        try:
            from relationship_engine.builder import build_relationships  # noqa: PLC0415
            rel_doc_id = doc_id or _derive_doc_id(args.pdf_path)
            build_relationships(
                pages_dir=pdf_parser_out,
                tables_dir=table_out,
                images_dir=vision_out,
                kpi_dir=kpi_out,
                tree_path=f"{tree_out}/tree_index.json",
                out_path=rel_out_path,
                doc_id=rel_doc_id,
                verbose=args.verbose,
            )
        except Exception as exc:  # noqa: BLE001 — non-fatal stage
            print(f"[WARN] relationship_engine failed: {exc} -- continuing.",
                  file=sys.stderr)
    _mark("relationship_engine", _t0)

    # ── 9b. Block-level index (opt-in) ────────────────────────────────────────
    # Builds <block_index_out>/blocks.json from every upstream artefact:
    # region_router regions (preferred), pdf_parser layout (fallback),
    # table_engine JSONs, vision_engine JSONs, tree_index hierarchy.
    # Every block carries the full metadata spec (bbox, hierarchy_level,
    # reading_order, semantic_labels, ocr/layout metadata) and the
    # structured content is NEVER flattened. See block_index/README.md.
    if args.use_block_index:
        _t0 = time.perf_counter()
        block_index_out = (
            os.path.join(pdf_parser_out, "block_index")
            if args.corpus_dir
            else "block_index/output"
        )
        print(f"\n[+] Building block-level PageIndex -> {block_index_out}/ ...")
        try:
            from block_index import (              # noqa: PLC0415
                BlockIndexBuilder,
                BlockStore,
                LayoutAwareChunker,
            )
            import block_index.config as _bi_cfg   # noqa: PLC0415
            bi_doc_id = doc_id or _derive_doc_id(args.pdf_path)
            builder = BlockIndexBuilder(
                pages_dir   = pdf_parser_out,
                tables_dir  = table_out,
                vision_dir  = vision_out,
                regions_dir = os.path.join(pdf_parser_out, "regions"),
                tree_path   = f"{tree_out}/tree_index.json",
                doc_id      = bi_doc_id,
                output_dir  = block_index_out,
                verbose     = args.verbose,
            )
            blocks = builder.build()
            if args.block_index_chunk:
                store   = BlockStore.from_blocks(blocks, doc_id=bi_doc_id)
                chunker = LayoutAwareChunker()
                chunks  = chunker.chunk_store(store)
                chunks_path = os.path.join(
                    block_index_out, _bi_cfg.CHUNKS_JSON_NAME,
                )
                with open(chunks_path, "w", encoding="utf-8") as _fh:
                    json.dump({
                        "doc_id":      bi_doc_id,
                        "chunk_count": len(chunks),
                        "chunks":      [c.to_dict() for c in chunks],
                    }, _fh, ensure_ascii=False,
                       indent=_bi_cfg.INDENT_JSON)
                print(f"    {len(chunks)} chunk(s) -> {chunks_path}")
        except Exception as exc:  # noqa: BLE001 — non-fatal stage
            print(f"[WARN] block_index failed: {exc} -- continuing.",
                  file=sys.stderr)
        _mark("block_index", _t0)

    # ── Final. Update corpus registry (multi-doc mode only) ──────────────────
    if args.corpus_dir:
        try:
            doc = build_document_from_outputs(
                doc_id=doc_id,
                source_pdf=args.pdf_path,
                corpus_dir=args.corpus_dir,
            )
            upsert_document(args.corpus_dir, doc)
            print(f"\n[corpus] Registered '{doc_id}' "
                  f"({doc.total_pages} pages) → {args.corpus_dir}/corpus_index.json")
        except Exception as exc:
            print(f"[WARN] could not update corpus index: {exc}", file=sys.stderr)

    # ── Persist per-stage timings for regression spotting. ───────────────────
    _stage_timings["__total__"] = round(time.perf_counter() - _pipeline_start, 3)
    try:
        timing_doc_id = doc_id or _derive_doc_id(args.pdf_path)
        os.makedirs("logs", exist_ok=True)
        timing_path = os.path.join("logs", f"timing_{timing_doc_id}.json")
        with open(timing_path, "w", encoding="utf-8") as _fh:
            json.dump(_stage_timings, _fh, indent=2, sort_keys=True)
        if args.verbose:
            top = sorted(
                ((k, v) for k, v in _stage_timings.items() if k != "__total__"),
                key=lambda kv: kv[1],
                reverse=True,
            )[:3]
            top_str = ", ".join(f"{k}={v:.1f}s" for k, v in top)
            print(f"\n[timing] total={_stage_timings['__total__']:.1f}s  "
                  f"top-3: {top_str}  → {timing_path}")
    except Exception as exc:  # noqa: BLE001 — telemetry must not fail the run
        print(f"[WARN] could not write timing log: {exc}", file=sys.stderr)

    if args.corpus_dir:
        print(
            f"\n✓ Index built. Ask questions across the corpus with:\n"
            f"    python query.py --corpus-dir {args.corpus_dir} --query \"...\""
        )
    else:
        print(
            "\n✓ Index built. Ask questions with:\n"
            "    python query.py --query \"...\" --model qwen2.5:3b"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
