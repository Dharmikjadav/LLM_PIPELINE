"""CLI wrapper for the Pass A KPI discovery scanner.

Usage
─────
    python -m kpi_engine.run_discovery \\
        --unified-dir output/unified \\
        --output      kpi_engine/output \\
        --verbose

    # Override the sector (otherwise read from <pages-dir>/company.json):
    python -m kpi_engine.run_discovery \\
        --unified-dir output/unified \\
        --output      kpi_engine/output \\
        --sector      formulations
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kpi_engine import config
from kpi_engine.discovery import discover_and_save


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kpi_engine.run_discovery",
        description="Scan unified pages for sector-aware KPI mentions.",
    )
    ap.add_argument(
        "--unified-dir",
        default=f"{config.DEFAULT_PAGES_DIR}/unified",
        help="Directory of unified page_NNN.json files "
             "(default: output/unified).",
    )
    ap.add_argument(
        "--pages-dir",
        default=None,
        help="Pdf_parser output directory; used to locate company.json. "
             "Defaults to the parent of --unified-dir.",
    )
    ap.add_argument(
        "--output",
        default=config.DEFAULT_OUTPUT_DIR,
        help=f"KPI engine output dir (default: {config.DEFAULT_OUTPUT_DIR}).",
    )
    ap.add_argument(
        "--sector",
        default=None,
        help="Override the sector (skips company.json lookup). One of "
             "formulations, api_bulk_drug, biotechnology, "
             "hospitals_healthcare, nutraceuticals, medical_devices, "
             "ophthalmic, animal_health, ayurveda.",
    )
    ap.add_argument("--templates-dir", default=None,
                    help="Override config/kpi_templates path.")
    ap.add_argument("--snippet-chars", type=int, default=160,
                    help="Width of the snippet window per match (default 160).")
    ap.add_argument("--cap-per-kpi-page", type=int, default=5,
                    help="Max candidates retained per (kpi_key, page) "
                         "(default 5).")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    try:
        cand_path, sum_path = discover_and_save(
            unified_dir=args.unified_dir,
            output_dir=args.output,
            pages_dir=args.pages_dir,
            sector=args.sector,
            templates_dir=args.templates_dir,
            snippet_chars=args.snippet_chars,
            cap_per_kpi_page=args.cap_per_kpi_page,
            verbose=args.verbose,
        )
    except FileNotFoundError as exc:
        print(f"[discovery] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[discovery] failed: {exc}", file=sys.stderr)
        return 1

    print(f"discovered_kpis → {cand_path}")
    print(f"summary         → {sum_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
