"""CLI for the Pass B rule + LLM + verifier driver.

Usage
─────
    python -m kpi_engine.run_pass_b \\
        --unified-dir   output/unified \\
        --discovered    kpi_engine/output/json/discovered_kpis.json \\
        --output        kpi_engine/output \\
        --doc-id        sun_pharma_ar_2023 \\
        --verbose

    # Disable LLM fallback (rules + verifier only — fast, fully offline):
    python -m kpi_engine.run_pass_b ... --no-llm
"""

from __future__ import annotations

import argparse
import sys

from kpi_engine import config
from kpi_engine.llm_extractor import LlmExtractorConfig
from kpi_engine.rule_runner import run_pass_b_and_save


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kpi_engine.run_pass_b",
        description="Run the Pass B rule + LLM + verifier driver.",
    )
    ap.add_argument("--unified-dir",
                    default=f"{config.DEFAULT_PAGES_DIR}/unified",
                    help="Directory of unified page_NNN.json files.")
    ap.add_argument("--discovered",
                    default=f"{config.DEFAULT_OUTPUT_DIR}/json/discovered_kpis.json",
                    help="Path to discovered_kpis.json (Step 5 output).")
    ap.add_argument("--pages-dir", default=None,
                    help="pdf_parser output directory; used to locate "
                         "company.json. Defaults to parent of --unified-dir.")
    ap.add_argument("--output", default=config.DEFAULT_OUTPUT_DIR,
                    help="KPI engine output directory.")
    ap.add_argument("--doc-id", default="doc",
                    help="Document slug stamped on every emitted row.")
    ap.add_argument("--sector", default=None,
                    help="Override the sector (skips company.json lookup).")
    ap.add_argument("--templates-dir", default=None,
                    help="Override config/kpi_templates path.")
    ap.add_argument("--default-period", default=None,
                    help="Period to use when neither the source nor the "
                         "row label discloses one (e.g. \"FY2024\").")
    ap.add_argument("--consolidated", default=None,
                    choices=["true", "false"],
                    help="Force is_consolidated on every row.")
    ap.add_argument("--no-llm", action="store_true",
                    help="Disable the LLM fallback. Faster, fully offline. "
                         "Only rule-path rows are produced.")
    ap.add_argument("--text-model", default="qwen2.5:3b",
                    help="Ollama text model for the LLM fallback "
                         "(default: qwen2.5:3b).")
    ap.add_argument("--ollama-host", default="http://127.0.0.1:11434",
                    help="Ollama URL.")
    ap.add_argument("--cache-dir",
                    default=f"{config.DEFAULT_OUTPUT_DIR}/llm_cache",
                    help="LLM call cache directory (sha256-keyed JSON files).")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    is_cons: bool | None = None
    if args.consolidated == "true":
        is_cons = True
    elif args.consolidated == "false":
        is_cons = False

    llm_cfg = LlmExtractorConfig(
        model=args.text_model,
        host=args.ollama_host,
        cache_dir=args.cache_dir,
    )
    try:
        ver_path, rej_path, sum_path = run_pass_b_and_save(
            unified_dir=args.unified_dir,
            discovered_path=args.discovered,
            output_dir=args.output,
            pages_dir=args.pages_dir,
            doc_id=args.doc_id,
            sector=args.sector,
            templates_dir=args.templates_dir,
            is_consolidated=is_cons,
            default_period=args.default_period,
            enable_llm_fallback=not args.no_llm,
            llm_cfg=llm_cfg,
            verbose=args.verbose,
        )
    except FileNotFoundError as exc:
        print(f"[pass_b] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[pass_b] failed: {exc}", file=sys.stderr)
        return 1

    print(f"sector_kpis           → {ver_path}")
    print(f"sector_kpis_rejected  → {rej_path}")
    print(f"summary               → {sum_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
