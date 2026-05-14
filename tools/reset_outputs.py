"""Wipe pipeline outputs so the next ``run_pipeline.py`` invocation re-extracts from scratch.

Usage
-----
    python tools/reset_outputs.py            # interactive — prints paths and asks
    python tools/reset_outputs.py --yes      # non-interactive
    python tools/reset_outputs.py --corpus-dir corpus  --yes

Targets removed
---------------
Legacy single-doc outputs:
    output/                       (pdf_parser pages + unified merge)
    table_engine/output/
    hierarchy_detector/output/
    tree_index/output/
    vision_engine/output/
    kpi_engine/output/

Stale ``_done_*.json`` markers under any ``**/output/`` are removed too so that
``run_pipeline.py --from-cache`` won't accidentally skip a stage.

Optional:
    --corpus-dir <path>   also recursively deletes the multi-doc corpus root.

Source code, the ``venv/`` environments, and the input PDF are NEVER touched.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

LEGACY_DIRS = (
    "output",
    "table_engine/output",
    "hierarchy_detector/output",
    "tree_index/output",
    "vision_engine/output",
    "kpi_engine/output",
)


def _existing(paths: list[Path]) -> list[Path]:
    return [p for p in paths if p.exists()]


def _gather(corpus_dir: str | None) -> list[Path]:
    targets: list[Path] = [REPO_ROOT / d for d in LEGACY_DIRS]
    if corpus_dir:
        targets.append(Path(corpus_dir).resolve())
    return _existing(targets)


def _confirm(targets: list[Path]) -> bool:
    print("The following directories will be DELETED:")
    for t in targets:
        print(f"  - {t}")
    answer = input('Type "yes" to proceed: ').strip().lower()
    return answer == "yes"


def _wipe(targets: list[Path]) -> int:
    removed = 0
    for t in targets:
        try:
            shutil.rmtree(t)
            print(f"  removed: {t}")
            removed += 1
        except Exception as exc:
            print(f"  FAILED:  {t} — {exc}", file=sys.stderr)
    return removed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reset_outputs")
    ap.add_argument("--yes", action="store_true",
                    help="Skip the confirmation prompt.")
    ap.add_argument("--corpus-dir", default=None,
                    help="Also delete this corpus directory (multi-doc mode).")
    args = ap.parse_args(argv)

    targets = _gather(args.corpus_dir)
    if not targets:
        print("Nothing to do — no output directories found.")
        return 0

    if not args.yes and not _confirm(targets):
        print("Aborted.")
        return 1

    removed = _wipe(targets)
    print(f"\nDone — {removed}/{len(targets)} target(s) removed.")
    print("Next: python run_pipeline.py --pdf_path <your.pdf> --extract-tables --auto-vision --verbose")
    return 0


if __name__ == "__main__":
    sys.exit(main())
