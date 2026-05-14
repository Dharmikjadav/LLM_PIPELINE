"""
One-time installer for the Ollama models the pipeline needs.

What it does
────────────
1. Checks that Ollama is running.
2. Pulls each model in `MODELS` that isn't already installed (streamed progress).
3. Runs a tiny smoke test on each new model to confirm it actually responds.

Tiers
─────
You can pass ``--tier {minimal,balanced,full}`` to control how much disk you
spend. The defaults match the conversation defaults in CLAUDE.md / README.md.

  minimal  ≈  3.7 GB:  llama3.2 + moondream
  balanced ≈  6.7 GB:  llama3.2 + moondream + qwen2.5:3b   (recommended)
  full     ≈ 15.0 GB:  llama3.2 + qwen3.5:9b + llava + moondream

Usage
─────
    python setup_ollama.py
    python setup_ollama.py --tier minimal
    python setup_ollama.py --host http://192.168.1.10:11434
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Iterator

import requests


TIERS: dict[str, list[str]] = {
    "minimal":  ["llama3.2", "moondream"],
    "balanced": ["llama3.2", "moondream", "qwen2.5:3b"],
    "full":     ["llama3.2", "qwen3.5:9b", "llava", "moondream"],
}

TIER_SIZES_GB = {"minimal": 3.7, "balanced": 6.7, "full": 15.0}


# ── Hardware detection ───────────────────────────────────────────────────────

def _detect_ram_gb() -> float | None:
    """Return total system RAM in GB (or None if psutil unavailable)."""
    try:
        import psutil  # type: ignore
    except ImportError:
        return None
    return psutil.virtual_memory().total / 1024 ** 3


def _detect_gpu_vram_gb() -> float | None:
    """Return total VRAM of the first NVIDIA GPU (or None if no GPU)."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            timeout=5, stderr=subprocess.DEVNULL,
        ).decode().strip().splitlines()
        if not out:
            return None
        # First card; "16384" → 16.0 GB.
        return float(out[0].strip()) / 1024.0
    except Exception:
        return None


def recommend_tier() -> tuple[str, str]:
    """Return ``(tier_name, reason)`` for the current machine.

    Logic:
      - GPU with >=12 GB VRAM → 'full' (workstation)
      - >=24 GB RAM           → 'full'
      - >=12 GB RAM           → 'balanced' (recommended default)
      - <12 GB RAM            → 'minimal'
      - Unknown               → 'balanced'
    """
    vram = _detect_gpu_vram_gb()
    ram  = _detect_ram_gb()

    if vram and vram >= 12:
        return "full", f"NVIDIA GPU with {vram:.0f} GB VRAM detected"
    if ram is None:
        return "balanced", "psutil not installed — defaulting to balanced (safe choice)"
    if ram >= 24:
        return "full", f"{ram:.0f} GB RAM — plenty for 7B+ models"
    if ram >= 12:
        return "balanced", f"{ram:.0f} GB RAM — comfortable for 3B/moondream"
    return "minimal", f"only {ram:.0f} GB RAM — keep models tiny to avoid OOM"


# ── Pretty printing ──────────────────────────────────────────────────────────

def _color(text: str, code: str) -> str:
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{code}m{text}\033[0m"


def _ok(msg: str)   -> None: print(f"  {_color('OK', '32')}    {msg}")
def _warn(msg: str) -> None: print(f"  {_color('WARN', '33')}  {msg}")
def _err(msg: str)  -> None: print(f"  {_color('ERR', '31')}   {msg}")
def _info(msg: str) -> None: print(f"  {_color('...', '90')}   {msg}")


# ── Ollama API helpers ───────────────────────────────────────────────────────

def is_ollama_up(host: str, timeout: int = 5) -> bool:
    try:
        r = requests.get(f"{host}/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def list_installed(host: str) -> list[str]:
    try:
        r = requests.get(f"{host}/api/tags", timeout=5)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def stream_pull(host: str, model: str) -> bool:
    """Stream `/api/pull` and print one-line progress until the model is pulled."""
    payload = {"name": model, "stream": True}
    try:
        with requests.post(f"{host}/api/pull", json=payload, stream=True, timeout=None) as r:
            if r.status_code != 200:
                _err(f"pull {model!r} returned HTTP {r.status_code}")
                return False
            last_status = ""
            for raw in r.iter_lines():
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                status = data.get("status", "")
                if "error" in data:
                    _err(f"{model}: {data['error']}")
                    return False
                if status and status != last_status:
                    if "total" in data and "completed" in data and data["total"]:
                        pct = 100 * data["completed"] / data["total"]
                        sys.stdout.write(f"\r    {status:<30}  {pct:5.1f}%")
                    else:
                        sys.stdout.write(f"\r    {status:<60}")
                    sys.stdout.flush()
                    last_status = status
            sys.stdout.write("\n")
        return True
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        _err("interrupted")
        return False
    except Exception as exc:
        sys.stdout.write("\n")
        _err(f"pull {model!r} failed: {exc}")
        return False


def smoke_test(host: str, model: str) -> bool:
    """Send a one-token prompt to confirm the model loads and responds."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word: OK"}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 8},
    }
    try:
        t0 = time.time()
        r = requests.post(f"{host}/api/chat", json=payload, timeout=120)
        if r.status_code != 200:
            _err(f"{model}: HTTP {r.status_code}")
            return False
        content = (r.json().get("message", {}) or {}).get("content", "")
        elapsed = time.time() - t0
        if content.strip():
            _ok(f"{model}  responded in {elapsed:.1f}s  →  {content.strip()[:40]!r}")
            return True
        _warn(f"{model}  responded but with empty content")
        return False
    except Exception as exc:
        _err(f"{model}  smoke test failed: {exc}")
        return False


# ── Main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="setup_ollama",
        description="Pull and verify the Ollama models needed by the pipeline.",
    )
    ap.add_argument("--tier", choices=tuple(TIERS), default=None,
                    help="Model tier. If omitted, picks one based on detected RAM/GPU. "
                         "minimal=3.7GB, balanced=6.7GB (recommended), full=15GB.")
    ap.add_argument("--auto", action="store_true",
                    help="Skip the tier prompt; use the auto-detected recommendation as-is.")
    ap.add_argument("--host",
                    default=os.environ.get("OLLAMA_API_BASE", "http://localhost:11434"),
                    help="Ollama URL (default: http://localhost:11434)")
    ap.add_argument("--extra", nargs="*", default=[], metavar="MODEL",
                    help="Additional model tags to pull beyond the chosen tier.")
    ap.add_argument("--skip-smoke-test", action="store_true",
                    help="Skip the post-pull smoke test (faster, but less safe).")
    args = ap.parse_args(argv)

    # ── Tier selection ──
    if args.tier is None:
        rec_tier, reason = recommend_tier()
        print(f"\n  Auto-detected hardware → recommends tier "
              f"{_color(rec_tier, '1')}  ({reason})")
        print(f"  Disk usage: ~{TIER_SIZES_GB[rec_tier]:.1f} GB")
        if args.auto:
            args.tier = rec_tier
        else:
            try:
                resp = input(f"  Use '{rec_tier}'? [Y/n/minimal/balanced/full]: ").strip().lower()
            except EOFError:
                resp = ""
            if resp in ("", "y", "yes"):
                args.tier = rec_tier
            elif resp in TIERS:
                args.tier = resp
            elif resp in ("n", "no"):
                _err("Cancelled. Pass --tier explicitly or rerun with --auto.")
                return 1
            else:
                _err(f"Unknown response {resp!r}. Pass --tier explicitly.")
                return 1

    print(f"\nPageIndex Ollama setup — tier={_color(args.tier, '1')}\n")

    if not is_ollama_up(args.host):
        _err(f"Ollama not reachable at {args.host}")
        _info("Install: https://ollama.com/download   then run `ollama serve`")
        return 1
    _ok(f"Ollama is running at {args.host}")

    targets = list(dict.fromkeys(TIERS[args.tier] + list(args.extra)))
    installed = set(list_installed(args.host))

    print()
    print(f"  Will ensure {len(targets)} model(s) are available:")
    for m in targets:
        marker = "already pulled" if any(m == ins or m == ins.split(":")[0] for ins in installed) else "needs pull"
        print(f"    - {m:<25} {marker}")

    pulled: list[str] = []
    failures: list[str] = []
    for model in targets:
        already = any(model == ins or model == ins.split(":")[0] for ins in installed)
        print()
        if already:
            _info(f"{model}  already pulled — skipping")
            continue
        print(f"  Pulling {_color(model, '1')} ...")
        if stream_pull(args.host, model):
            pulled.append(model)
        else:
            failures.append(model)

    if not args.skip_smoke_test:
        print()
        print("  Running smoke tests ...")
        for model in targets:
            smoke_test(args.host, model)

    print()
    if failures:
        _err(f"{len(failures)} model(s) failed to pull: {', '.join(failures)}")
        print("  Re-run this script after fixing connectivity / disk space.")
        return 1

    print(_color("Setup complete.", "1") + " You can now run:")
    print("    python doctor.py")
    print("    python run_pipeline.py --pdf_path your.pdf --fast-tree --vision-model moondream --verbose")
    return 0


if __name__ == "__main__":
    sys.exit(main())
