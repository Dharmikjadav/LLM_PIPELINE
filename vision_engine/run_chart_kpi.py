"""CLI for the vision-based chart KPI extractor (Step 11).

Two modes
─────────
1. **Single-page** — debug one (page, image, kpi) combination::

       python -m vision_engine.run_chart_kpi single \\
           --image     /tmp/render_p022.png \\
           --page      22 \\
           --page-text-file /tmp/page_022.txt \\
           --kpi       rnd_pct_revenue \\
           --doc-id    sun_pharma_ar_2023

2. **Batch** — render every chart page in a PDF and try every sector
   KPI against each rendered page. Reads
   ``<unified-dir>/page_NNN.json`` for the page caption used to
   verify quotes. Writes the rows to
   ``<output>/json/chart_kpis.json``::

       python -m vision_engine.run_chart_kpi batch \\
           --pdf      input.pdf \\
           --pages    22,23,69 \\
           --unified-dir output/unified \\
           --output   kpi_engine/output \\
           --sector   formulations \\
           --doc-id   sun_pharma_ar_2023

The batch mode is the practical surface the pipeline integrates with;
the single-page mode is for iterating on prompts and templates without
re-rendering.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from kpi_engine import config as kpi_config
from kpi_engine.models.kpi import KPIRow
from lib.kpi_templates import JsonKpiTemplateStore, KpiTemplate
from vision_engine.processors.chart_kpi_extractor import (
    ChartExtractorConfig,
    extract_kpi_via_chart,
)


# ── Helpers ─────────────────────────────────────────────────────────────────


def _read_page_text(path: str | os.PathLike[str]) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    return p.read_text(encoding="utf-8")


def _read_unified_text(unified_dir: Path, page_num: int) -> str:
    f = unified_dir / f"page_{page_num:03d}.json"
    if not f.is_file():
        return ""
    try:
        with f.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:  # noqa: BLE001
        return ""
    return str(data.get("text") or "")


def _resolve_templates(sector: str | None) -> list[KpiTemplate]:
    store = JsonKpiTemplateStore()
    if sector:
        return store.for_sector(sector)
    return store.all()


def _render_one_page(pdf_path: str, page_num: int, out_dir: Path,
                     scale: float = 2.0) -> Path:
    """Render one page of a PDF to a PNG and return the path. Uses PyMuPDF."""
    import fitz  # noqa: PLC0415
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_num - 1]
        mat = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_path = out_dir / f"render_p{page_num:03d}.png"
        pix.save(str(out_path))
        return out_path
    finally:
        doc.close()


# ── Subcommand: single ──────────────────────────────────────────────────────


def _cmd_single(args: argparse.Namespace) -> int:
    template_store = JsonKpiTemplateStore()
    template = None
    for t in template_store.all():
        if t.kpi_key == args.kpi:
            template = t
            break
    if template is None:
        print(f"[chart-kpi] unknown kpi_key: {args.kpi!r}", file=sys.stderr)
        return 1

    page_text = _read_page_text(args.page_text_file) if args.page_text_file else ""

    cfg = ChartExtractorConfig(
        model=args.model, host=args.ollama_host, cache_dir=args.cache_dir,
    )
    row = extract_kpi_via_chart(
        template=template,
        image_path=args.image,
        page_text=page_text,
        page_num=args.page,
        doc_id=args.doc_id,
        sector=args.sector,
        cfg=cfg,
    )
    if row is None:
        print(f"[chart-kpi] no row produced for {args.kpi} on page {args.page}")
        return 0

    print(json.dumps(asdict(row), ensure_ascii=False, indent=2))
    return 0


# ── Subcommand: batch ───────────────────────────────────────────────────────


def _cmd_batch(args: argparse.Namespace) -> int:
    pages = []
    if args.pages:
        try:
            pages = [int(p.strip()) for p in args.pages.split(",") if p.strip()]
        except ValueError:
            print(f"[chart-kpi] --pages must be comma-separated ints",
                  file=sys.stderr)
            return 1

    unified_dir = Path(args.unified_dir)
    output_dir = Path(args.output)

    templates = _resolve_templates(args.sector)
    if not templates:
        print(f"[chart-kpi] no templates loaded for sector={args.sector!r}",
              file=sys.stderr)
        return 1

    cfg = ChartExtractorConfig(
        model=args.model, host=args.ollama_host, cache_dir=args.cache_dir,
    )

    rows: list[KPIRow] = []
    tmp_root = tempfile.mkdtemp(prefix="chart_kpi_render_")
    try:
        for page_num in pages:
            try:
                image_path = _render_one_page(args.pdf, page_num, Path(tmp_root))
            except Exception as exc:  # noqa: BLE001
                print(f"[chart-kpi] render p{page_num} failed: {exc}",
                      file=sys.stderr)
                continue
            page_text = _read_unified_text(unified_dir, page_num)
            for tpl in templates:
                row = extract_kpi_via_chart(
                    template=tpl,
                    image_path=image_path,
                    page_text=page_text,
                    page_num=page_num,
                    doc_id=args.doc_id,
                    sector=args.sector,
                    cfg=cfg,
                )
                if row is None:
                    continue
                rows.append(row)
                if args.verbose:
                    print(f"  p.{page_num}  {tpl.kpi_key}  "
                          f"value={row.value}  warnings={row.warnings}")
    finally:
        # Don't blow up if cleanup fails — tmp_root will be cleaned on
        # next reboot.
        try:
            import shutil
            shutil.rmtree(tmp_root, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass

    json_dir = output_dir / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    out_path = json_dir / "chart_kpis.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump([asdict(r) for r in rows], fh, ensure_ascii=False, indent=2)

    print(f"[chart-kpi] {len(rows)} row(s) → {out_path}")
    return 0


# ── Argparse glue ───────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vision_engine.run_chart_kpi",
        description="Chart-based sector-aware KPI extraction.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # Common flags helper.
    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="moondream",
                       help="Ollama vision model (default: moondream).")
        p.add_argument("--ollama-host", default="http://127.0.0.1:11434")
        p.add_argument(
            "--cache-dir",
            default=f"{kpi_config.DEFAULT_OUTPUT_DIR}/chart_cache",
        )
        p.add_argument("--doc-id", default="doc")
        p.add_argument("--sector", default=None,
                       help="Sector slug; when omitted, every sector's "
                            "templates are tried (slow).")
        p.add_argument("--verbose", "-v", action="store_true")

    p_single = sub.add_parser("single",
                              help="Run one (image, page, kpi) combination.")
    p_single.add_argument("--image", required=True)
    p_single.add_argument("--page", type=int, required=True)
    p_single.add_argument("--page-text-file", default=None,
                          help="Path to a UTF-8 text file with the page caption.")
    p_single.add_argument("--kpi", required=True,
                          help="Target kpi_canonical (e.g. rnd_pct_revenue).")
    _add_common(p_single)
    p_single.set_defaults(func=_cmd_single)

    p_batch = sub.add_parser("batch",
                             help="Render multiple PDF pages and try every "
                                  "sector KPI against each.")
    p_batch.add_argument("--pdf", required=True)
    p_batch.add_argument("--pages", required=True,
                         help="Comma-separated 1-based page numbers.")
    p_batch.add_argument("--unified-dir",
                         default=f"{kpi_config.DEFAULT_PAGES_DIR}/unified")
    p_batch.add_argument("--output", default=kpi_config.DEFAULT_OUTPUT_DIR)
    _add_common(p_batch)
    p_batch.set_defaults(func=_cmd_batch)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
