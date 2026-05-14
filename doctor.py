"""
Pre-flight check for the PageIndex Vectorless RAG pipeline.

Verifies:
  1. Ollama is reachable at http://localhost:11434 (or $OLLAMA_API_BASE).
  2. Recommended models are pulled (text + vision).
  3. Each pipeline output directory exists when a previous index has been built.
  4. Optional: hardware (RAM, GPU) is sufficient for the chosen model tier.

Usage
─────
    python doctor.py
    python doctor.py --host http://192.168.1.10:11434
    python doctor.py --quiet     # exit 0 if ready, non-zero otherwise
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# Windows cp1252 consoles can't print unicode line-drawing chars without this.
try:  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:
    pass

import requests


# ── Recommended models ───────────────────────────────────────────────────────

# Routing / indexing tier — small + fast models that handle hierarchy
# detection, intent parsing, and tree-node summarisation. Default
# qwen2.5:3b in run_pipeline.py (--text-model).
RECOMMENDED_TEXT = ["qwen2.5:3b", "llama3.2", "qwen3:8b"]

# Vision tier — qwen2.5vl:7b is the PRIMARY per the project's
# enterprise architecture spec, sized for the 16 GB GPU class
# (e.g. RTX 5070 Ti Super). Sharper structured-categories coverage
# (~13/15) than the 3B class. qwen2.5vl:3b stays as a faster alternate.
# moondream is the speed-first path (~3 s/page, weaker structure).
# NOT recommended: 32B+ VLMs (no useful return on the speed cost).
# NOT used: vision models as primary OCR (PaddleOCR + SuryaOCR own OCR).
RECOMMENDED_VISION = ["qwen2.5vl:7b", "qwen2.5vl:3b", "moondream"]

# QA tier — qwen2.5:14b is the PRIMARY per the project's enterprise
# architecture spec. Strong multi-step numeric reasoning, ~9 GB on
# disk, fits 16 GB GPUs with vision-encoder side-by-side. gemma3:12b
# and mistral-small listed as recommended alternates; qwen3:8b for
# smaller VRAM budgets.
RECOMMENDED_QA = ["qwen2.5:14b", "gemma3:12b", "mistral-small", "qwen3:8b", "qwen2.5:3b"]

# Output dirs to check (only as informational — empty dirs are fine if you
# haven't run the indexing pipeline yet).
EXPECTED_DIRS = [
    "output/json",
    "output/unified",
    "tree_index/output",
    "vision_engine/output",
    "table_engine/output",
    "hierarchy_detector/output",
    "kpi_engine/output",
]

# Specific files produced by the optimization phases. We surface their
# presence/absence so users can spot a broken/half-built index.
EXPECTED_FILES = [
    ("output/_classification.json",           "page classifier output"),
    ("kpi_engine/output/json/all_kpis.json",  "KPI extraction"),
    ("kpi_engine/output/json/kpi_index.json", "flat KPI index"),
    ("output/relationships.json",             "relationship engine"),
]


# ── Pretty-printing helpers (no external dependency) ─────────────────────────

class _C:
    OK   = "\033[32m"
    WARN = "\033[33m"
    ERR  = "\033[31m"
    DIM  = "\033[90m"
    BOLD = "\033[1m"
    END  = "\033[0m"


def _supports_color() -> bool:
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(text: str, color: str) -> str:
    if not _supports_color():
        return text
    return f"{color}{text}{_C.END}"


def _ok(msg: str)    -> None: print(f"  {_c('[OK]',    _C.OK)}   {msg}")
def _warn(msg: str)  -> None: print(f"  {_c('[WARN]',  _C.WARN)} {msg}")
def _err(msg: str)   -> None: print(f"  {_c('[ERROR]', _C.ERR)} {msg}")
def _info(msg: str)  -> None: print(f"  {_c('[INFO]',  _C.DIM)} {msg}")
def _section(name: str) -> None:
    print()
    print(_c(f"-- {name} " + "-" * (60 - len(name)), _C.BOLD))


# ── Checks ───────────────────────────────────────────────────────────────────

def check_ollama_up(host: str) -> tuple[bool, list[dict[str, Any]]]:
    """Hit /api/tags. Return (is_up, model_list)."""
    try:
        resp = requests.get(f"{host}/api/tags", timeout=5)
        if resp.status_code != 200:
            _err(f"Ollama returned HTTP {resp.status_code} from {host}")
            return False, []
        data = resp.json()
        models = data.get("models", [])
        _ok(f"Ollama is running at {host}")
        return True, models
    except requests.ConnectionError:
        _err(f"Cannot connect to Ollama at {host}")
        _info("Start Ollama: `ollama serve` (or check it's installed)")
        return False, []
    except Exception as exc:
        _err(f"Unexpected error: {exc}")
        return False, []


def check_models(installed: list[dict[str, Any]]) -> dict[str, bool]:
    """Compare installed models against the recommended sets."""
    names = {m.get("name", "").split(":")[0]: m.get("name", "") for m in installed}
    full_names = {m.get("name", "") for m in installed}

    results: dict[str, bool] = {}

    def has(model_id: str) -> bool:
        # Exact tag match wins; otherwise check by base-name (e.g. "qwen2.5").
        return model_id in full_names or model_id.split(":")[0] in names

    print()
    print("  Required tier — at least ONE per category:")
    print()
    print("  Text reasoning models:")
    for m in RECOMMENDED_TEXT:
        if has(m):
            _ok(f"{m} present")
            results[m] = True
        else:
            _warn(f"{m} not pulled")
            results[m] = False

    print()
    print("  Vision models (charts, scanned pages):")
    for m in RECOMMENDED_VISION:
        if has(m):
            _ok(f"{m} present")
            results[m] = True
        else:
            _warn(f"{m} not pulled")
            results[m] = False

    print()
    print("  QA models (used by query.py):")
    for m in RECOMMENDED_QA:
        if has(m):
            _ok(f"{m} present")
            results[m] = True
        else:
            _info(f"{m} not pulled (optional)")
            results[m] = False

    return results


def check_python_deps() -> bool:
    """Verify the heavy deps actually import."""
    deps = {
        "fitz":         "pymupdf",
        "pdfplumber":   "pdfplumber",
        "PIL":          "Pillow",
        "requests":     "requests",
        "numpy":        "numpy",
    }
    optional_deps = {
        "litellm":      "litellm  (needed for pageindex_core / TOC-first builder)",
        "yaml":         "pyyaml   (needed for pageindex_core)",
        "camelot":      "camelot-py[cv] (needed for advanced table extraction)",
        # PaddleOCR is now optional — pdf_parser only loads it when the page
        # classifier flags a page as scanned (needs_ocr). Digital-only PDFs
        # never trigger it.
        "paddleocr":    "paddleocr (OCR fallback for scanned pages; optional)",
    }
    all_ok = True
    for mod, install_hint in deps.items():
        try:
            __import__(mod)
            _ok(f"{install_hint}")
        except ImportError:
            _err(f"missing: pip install {install_hint}")
            all_ok = False
    for mod, install_hint in optional_deps.items():
        try:
            __import__(mod)
            _ok(f"{install_hint}")
        except ImportError:
            _warn(f"optional missing: pip install {install_hint}")

    # Hybrid retrieval — opt-in semantic re-ranker. Probe via the module's
    # own dep list so this stays a single source of truth between doctor.py
    # and the rest of the system.
    try:
        from hybrid_retrieval.deps import HYBRID_AVAILABLE, MISSING_DEPS  # noqa: PLC0415
        if HYBRID_AVAILABLE:
            _ok("hybrid retrieval: torch + sentence-transformers + faiss-cpu present")
        else:
            _info(f"hybrid retrieval not available — missing: {', '.join(MISSING_DEPS)}")
            _info("  install: pip install -r hybrid_retrieval/requirements.txt")
    except ImportError:
        _info("hybrid_retrieval module not present (optional)")
    return all_ok


def check_pdf_parser_advanced() -> None:
    """Probe the Phase-1/Phase-2 OCR pipeline deps (opencv, pypdfium2,
    Surya) and report GPU availability for Surya.
    """
    # Required for the new OCR routing path.
    try:
        import cv2  # noqa: PLC0415, F401
        _ok(f"opencv-python-headless ({cv2.__version__})")
    except ImportError:
        _err("missing: pip install opencv-python-headless")

    try:
        import pypdfium2 as pdfium  # noqa: PLC0415
        # pypdfium2 4.x uses V_PYPDFIUM2 / V_LIBPDFIUM; older builds used
        # __version__. Probe both so the doctor doesn't mis-report "?".
        ver = (getattr(pdfium, "V_PYPDFIUM2", None)
               or getattr(pdfium, "__version__", None)
               or "unknown")
        _ok(f"pypdfium2 ({ver}) — high-DPI renderer")
    except ImportError:
        _warn("optional missing: pip install pypdfium2 "
              "(falls back to fitz at lower DPI)")

    # Surya is opt-in via pdf_parser/requirements-advanced.txt.
    try:
        from pdf_parser.extractors.surya_ocr import is_available  # noqa: PLC0415
        if is_available():
            _ok("surya-ocr installed — used for poor-quality scans")
            # Probe GPU when available so users know whether Surya will
            # actually run on the RTX card or fall back to CPU.
            try:
                import torch  # noqa: PLC0415
                if torch.cuda.is_available():
                    name = torch.cuda.get_device_name(0)
                    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1 << 30)
                    _ok(f"  CUDA available — Surya on GPU "
                        f"({name}, {vram_gb:.1f} GB VRAM)")
                else:
                    _warn("  torch installed but CUDA not available — Surya "
                          "will run CPU-only (much slower)")
            except ImportError:
                _info("  torch not installed — Surya may not run; "
                      "see pdf_parser/requirements-advanced.txt")
        else:
            _info("surya-ocr not installed (optional — PaddleOCR fallback "
                  "is used). To enable: "
                  "pip install -r pdf_parser/requirements-advanced.txt")
    except ImportError:
        _info("pdf_parser advanced OCR module not present (skipping)")


def check_ollama_parallelism_hint() -> None:
    """OLLAMA_NUM_PARALLEL is server-side; we can't read it from the client.
    Print a hint so users know vision worker threads need it set."""
    _info("set OLLAMA_NUM_PARALLEL=4 in the env that runs `ollama serve` so "
          "vision worker threads don't queue server-side")


def check_hybrid_only() -> int:
    """Fast path for `doctor.py --check-hybrid`. Exit 0 when the optional
    semantic stack is installed, 1 otherwise. Skips Ollama / models /
    output-dir checks. Useful in CI so a hybrid-disabled build stays fast.
    """
    try:
        from hybrid_retrieval.deps import HYBRID_AVAILABLE, MISSING_DEPS  # noqa: PLC0415
    except ImportError:
        print("hybrid_retrieval module not present")
        return 1
    if HYBRID_AVAILABLE:
        print("hybrid retrieval ready (torch + sentence-transformers + faiss-cpu present)")
        return 0
    print(f"hybrid retrieval missing: {', '.join(MISSING_DEPS)}")
    print("install: pip install -r hybrid_retrieval/requirements.txt")
    return 1


def check_multi_hop_only() -> int:
    """Fast path for `doctor.py --check-multi-hop`. Probes that the
    planner module imports cleanly. Doesn't probe Ollama (the planner
    falls back gracefully when Ollama is down).
    """
    try:
        from qa_engine.planner import MultiHopPlanner  # noqa: PLC0415, F401
        from relationship_engine import build_relationships  # noqa: PLC0415, F401
        from lib.relationship_expansion import expand, should_expand  # noqa: PLC0415, F401
    except ImportError as exc:
        print(f"multi-hop reasoning not available: {exc}")
        return 1
    print("multi-hop reasoning ready (planner + relationship engine + expansion present)")
    return 0


def check_output_dirs(project_root: Path) -> None:
    found_any = False
    for rel in EXPECTED_DIRS:
        full = project_root / rel
        if full.exists() and any(full.iterdir()):
            count = sum(1 for _ in full.rglob("*") if _.is_file())
            _ok(f"{rel}/ ({count} file{'s' if count != 1 else ''})")
            found_any = True
        else:
            _info(f"{rel}/  not yet built")
    for rel, label in EXPECTED_FILES:
        full = project_root / rel
        if full.exists():
            try:
                kb = full.stat().st_size / 1024
                _ok(f"{rel}  ({label}, {kb:.1f} KB)")
            except OSError:
                _ok(f"{rel}  ({label})")
            found_any = True
        else:
            _info(f"{rel}  ({label}) not yet built")
    if not found_any:
        _info("No pipeline outputs found — run `python run_pipeline.py --pdf_path X.pdf` first")


def check_recent_timing(project_root: Path) -> None:
    """Surface the most recent indexing run's per-stage timing log.

    Produced by run_pipeline.py at the end of every pipeline run; useful
    for spotting regressions ("vision used to be 90 s, now 600 s — what
    changed?") without re-instrumenting.
    """
    log_dir = project_root / "logs"
    if not log_dir.exists():
        _info("logs/  no timing logs yet")
        return
    files = sorted(
        log_dir.glob("timing_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not files:
        _info("logs/  no timing logs yet")
        return
    latest = files[0]
    try:
        with open(latest, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        _info(f"{latest.name}: unreadable")
        return
    total = float(data.get("__total__", 0.0) or 0.0)
    others = sorted(
        ((k, float(v)) for k, v in data.items() if k != "__total__"),
        key=lambda kv: kv[1],
        reverse=True,
    )[:3]
    top = ", ".join(f"{k}={v:.1f}s" for k, v in others) or "(no per-stage data)"
    _ok(f"last index: total={total:.1f}s  top: {top}  ({latest.name})")


def check_hardware() -> None:
    # psutil is optional; skip silently if absent.
    try:
        import psutil  # type: ignore
    except ImportError:
        _info("psutil not installed — skipping memory check (`pip install psutil`)")
        return
    mem = psutil.virtual_memory()
    total_gb = mem.total / 1024 ** 3
    avail_gb = mem.available / 1024 ** 3
    if total_gb >= 16:
        _ok(f"RAM: {total_gb:.1f} GB total, {avail_gb:.1f} GB free  →  llava + qwen3.5:9b OK")
    elif total_gb >= 8:
        _warn(f"RAM: {total_gb:.1f} GB total — use moondream + qwen2.5:3b for safety")
    else:
        _err(f"RAM: {total_gb:.1f} GB total — vision models may OOM; consider --no-vision")

    # GPU check via nvidia-smi.
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                timeout=5, stderr=subprocess.DEVNULL,
            ).decode().strip()
            for line in out.splitlines():
                _ok(f"GPU: {line.strip()}")
        except Exception:
            _info("nvidia-smi present but couldn't query")
    else:
        _info("No NVIDIA GPU detected — CPU inference (slower)")


def suggest_next_steps(ollama_up: bool, model_results: dict[str, bool]) -> None:
    print()
    if not ollama_up:
        print(_c("Next: install + start Ollama, then re-run this doctor.", _C.BOLD))
        print("  https://ollama.com/download")
        return

    missing_tier1 = not any(model_results.get(m) for m in RECOMMENDED_TEXT)
    missing_vision = not any(model_results.get(m) for m in RECOMMENDED_VISION)

    if missing_tier1 or missing_vision:
        print(_c("Next: pull missing models", _C.BOLD))
        print("  python setup_ollama.py")
        print("  (or manually:  ollama pull qwen2.5:3b  /  ollama pull moondream)")
    else:
        print(_c("All systems go. You can now run:", _C.BOLD))
        print("  python run_pipeline.py --pdf_path your.pdf --auto-vision --extract-tables --verbose")
        print("  python query.py --query \"...\"")
        print()
        print(_c("Optional: enable hybrid semantic re-ranker", _C.BOLD))
        print("  pip install -r hybrid_retrieval/requirements.txt")
        print("  python query.py --query \"...\" --hybrid")


# ── Main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="doctor",
        description="Verify the PageIndex Vectorless RAG environment is ready.",
    )
    ap.add_argument("--host",
                    default=os.environ.get("OLLAMA_API_BASE", "http://localhost:11434"),
                    help="Ollama URL (default: http://localhost:11434)")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress per-check output; only print summary + exit code.")
    ap.add_argument("--check-hybrid", action="store_true",
                    help="Only probe the hybrid_retrieval optional deps; "
                         "skip Ollama / model / output checks. Exit 0 if "
                         "available, 1 otherwise. Useful in CI.")
    ap.add_argument("--check-multi-hop", action="store_true",
                    help="Only probe that qa_engine.planner + the "
                         "relationship engine + the cross-page expander "
                         "import cleanly. Exit 0 if available.")
    ap.add_argument("--offline-audit", action="store_true",
                    help="Only print the offline-mode audit: which "
                         "env vars are set, whether the model caches "
                         "exist, whether Ollama is reachable. Exit 0 "
                         "always — informational. Use to confirm an "
                         "air-gapped deployment will not phone home.")
    args = ap.parse_args(argv)

    project_root = Path(__file__).resolve().parent

    if args.check_hybrid:
        return check_hybrid_only()
    if args.check_multi_hop:
        return check_multi_hop_only()
    if args.offline_audit:
        return _print_offline_audit()

    if args.quiet:
        # Redirect prints, then re-emit a minimal summary.
        import io
        buf = io.StringIO()
        sys.stdout = buf
        try:
            up, installed = check_ollama_up(args.host)
            results = check_models(installed) if up else {}
        finally:
            sys.stdout = sys.__stdout__
        ready = up and any(results.get(m) for m in RECOMMENDED_TEXT)
        print("READY" if ready else "NOT READY")
        return 0 if ready else 1

    print(_c("PageIndex Vectorless RAG — environment check", _C.BOLD))

    _section("Ollama server")
    up, installed = check_ollama_up(args.host)

    if up:
        _section("Models")
        results = check_models(installed)
        check_ollama_parallelism_hint()
    else:
        results = {}

    _section("Python dependencies")
    deps_ok = check_python_deps()

    _section("PDF parser — advanced OCR pipeline")
    check_pdf_parser_advanced()

    _section("Hardware")
    check_hardware()

    _section("Pipeline output directories")
    check_output_dirs(project_root)

    _section("Last index timing")
    check_recent_timing(project_root)

    _section("Offline mode")
    _print_offline_audit_inline()

    suggest_next_steps(up, results)

    # Exit code: 0 if Ollama up + at least one text model; non-zero otherwise.
    text_ok = any(results.get(m) for m in RECOMMENDED_TEXT)
    return 0 if (up and text_ok and deps_ok) else 1


def _print_offline_audit() -> int:
    """Top-level handler for ``doctor.py --offline-audit``.

    Calls ``lib.offline_guard.activate_offline_mode`` first so the audit
    reflects the state every entry point starts from, then prints the
    structured audit. Always exits 0 — informational only.
    """
    try:
        from lib.offline_guard import activate_offline_mode, offline_audit_lines
    except ImportError as exc:
        print(f"offline-audit unavailable: {exc}", file=sys.stderr)
        return 1
    activate_offline_mode()
    print(_c("Offline-mode audit", _C.BOLD))
    for line in offline_audit_lines():
        print(line)
    return 0


def _print_offline_audit_inline() -> None:
    """Same audit, but inline inside the full doctor.py output (no header)."""
    try:
        from lib.offline_guard import activate_offline_mode, offline_audit_lines
    except ImportError as exc:
        print(f"  offline-audit unavailable: {exc}")
        return
    activate_offline_mode()
    for line in offline_audit_lines():
        print(f"  {line}")


if __name__ == "__main__":
    sys.exit(main())
