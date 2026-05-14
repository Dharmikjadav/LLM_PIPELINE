"""
Subprocess invoker for the LiteParse Node.js CLI.

Public surface
──────────────
  - ``is_available()``        : True iff the `lit` binary is on PATH.
  - ``binary_version()``      : Best-effort `lit --version` lookup; "" on miss.
  - ``run_liteparse(pdf, ...)``: One subprocess call per PDF; returns
                                ``LiteParseResult`` with status + per-page paths.
  - ``LiteParseResult``       : Container the parser module reads.

Contract
────────
- One `lit parse` invocation per PDF — NOT per page. LiteParse handles
  per-page work internally and emits per-page JSON for us to read.
- Output JSON cached at
  ``<output_dir>/cache/<pdf_signature>/page_NNN.json`` keyed by
  ``(size, mtime)`` of the input PDF. Re-runs on the same unchanged
  PDF skip the subprocess entirely.
- All failure modes return a ``LiteParseResult`` with
  ``status != "ok"`` and a populated ``error`` field — never raises
  to the caller. The caller decides whether to fall back to the
  heuristic detector.

Subprocess env
──────────────
- Forwards the parent ``os.environ`` so offline guards in
  ``lib/offline_guard.py`` propagate (HF_HUB_OFFLINE etc.) — useful
  when LiteParse's optional OCR fallbacks use HF-cached models.
- Sets ``LITEPARSE_NONINTERACTIVE=1`` to defeat any TTY-detection
  prompts in the CLI.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

from liteparse_engine import config


# ── Result container ─────────────────────────────────────────────────────────

@dataclass
class LiteParseResult:
    """One PDF's-worth of LiteParse output (or the reason it failed)."""

    status:        str = "ok"            # "ok" | "binary_missing" | "timeout" | "exit_code" | "parse_error"
    pdf_path:      str = ""
    cache_dir:     str = ""              # where per-page JSONs live
    page_files:    dict[int, str] = field(default_factory=dict)
                                          # page_num → absolute path
    elapsed_sec:   float = 0.0
    cached:        bool = False           # True iff we skipped the subprocess
    binary_path:   str | None = None
    binary_version: str = ""
    error:         str = ""               # populated when status != "ok"
    stderr_tail:   str = ""               # last 1 KB of stderr for diagnostics

    def ok(self) -> bool:
        return self.status == "ok" and bool(self.page_files)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status":          self.status,
            "pdf_path":        self.pdf_path,
            "cache_dir":       self.cache_dir,
            "page_files":      {str(k): v for k, v in self.page_files.items()},
            "elapsed_sec":     round(self.elapsed_sec, 4),
            "cached":          self.cached,
            "binary_path":     self.binary_path,
            "binary_version":  self.binary_version,
            "error":           self.error,
            "stderr_tail":     self.stderr_tail,
        }


# ── Availability + version probe ─────────────────────────────────────────────

def is_available() -> bool:
    """True iff the `lit` CLI is callable on this machine."""
    return config.resolved_binary_path() is not None


_cached_version: str | None = None


def binary_version(timeout: float = 4.0) -> str:
    """Best-effort `lit --version` lookup. Returns "" if unknown.

    Result is memoised so we don't spawn `lit --version` on every page.
    """
    global _cached_version
    if _cached_version is not None:
        return _cached_version
    path = config.resolved_binary_path()
    if not path:
        _cached_version = ""
        return ""
    try:
        proc = subprocess.run(
            [path, "--version"],
            capture_output=True, text=True, timeout=timeout,
            env=_child_env(),
        )
        out = ((proc.stdout or "") + (proc.stderr or "")).strip().splitlines()
        _cached_version = out[0] if out else ""
    except Exception:
        _cached_version = ""
    return _cached_version


# ── Main entry point ─────────────────────────────────────────────────────────

def run_liteparse(
    pdf_path: str,
    output_dir: str | None = None,
    pages: list[int] | None = None,    # None = all pages
    lit_flags: list[str] | None = None,
    timeout: float | None = None,
    verbose: bool = False,
) -> LiteParseResult:
    """Run `lit parse` on ``pdf_path``, return a LiteParseResult.

    Args:
        pdf_path:   Path to the source PDF.
        output_dir: Root for cache + index files. Defaults to
                    ``config.output_dir()``.
        pages:      Optional page-list filter. LiteParse outputs every
                    page; this just selects which subset is reported
                    back to the caller. (We don't pass --pages to lit
                    because per-version flag support is inconsistent.)
        lit_flags:  Extra flags to forward to `lit parse`. Defaults to
                    ``config.DEFAULT_LIT_FLAGS``. Unknown flags are
                    dropped — see ``config.SUPPORTED_LIT_FLAGS``.
        timeout:    Total wall-clock budget. None = computed as
                    max(MIN, n_pages * PER_PAGE). Page count is read
                    via PyMuPDF when available.
        verbose:    Print the subprocess line + per-stage timing.

    Returns:
        LiteParseResult — always populated, never raises.
    """
    out_root = output_dir or config.output_dir()
    binary   = config.resolved_binary_path()

    result = LiteParseResult(
        pdf_path     = pdf_path,
        binary_path  = binary,
        binary_version = binary_version() if binary else "",
    )

    if not binary:
        result.status = "binary_missing"
        result.error  = (
            f"LiteParse binary not found. Set LITEPARSE_BIN= to the "
            f"absolute path of `lit`, or run `npm install -g liteparse`."
        )
        return result

    # ── Cache lookup ─────────────────────────────────────────────────────────
    pdf_sig = _pdf_signature(pdf_path)
    if pdf_sig is None:
        result.status = "parse_error"
        result.error  = f"PDF unreadable: {pdf_path}"
        return result
    cache_dir = os.path.join(out_root, config.CACHE_DIR_NAME, pdf_sig)
    result.cache_dir = cache_dir

    if _cache_complete(cache_dir):
        result.page_files = _enumerate_cache(cache_dir, pages)
        result.cached     = True
        if verbose:
            print(f"[liteparse] cache hit -> {cache_dir} "
                  f"({len(result.page_files)} page(s))")
        return result

    os.makedirs(cache_dir, exist_ok=True)

    # ── Build subprocess command ────────────────────────────────────────────
    flags = _sanitise_flags(lit_flags or config.DEFAULT_LIT_FLAGS)
    # Pass --dpi if not already in flags. DPI is sticky across versions.
    if not any(f == "--dpi" for f in flags):
        flags.extend(["--dpi", str(config.LITEPARSE_DPI)])

    # Optional opt-in for tesseract.js OCR (see config.py for why it's
    # off by default). The OCR-disabler flag is ``--no-ocr`` (NOT
    # ``--ocr`` which doesn't exist — LiteParse v1.5.3 has OCR on by
    # default with tesseract.js, which fetches its language data from
    # ``cdn.jsdelivr.net`` on first use). To re-enable LiteParse's
    # OCR path in an air-gapped deployment, the operator must set
    # BOTH ``LITEPARSE_ENABLE_OCR=1`` AND ``TESSDATA_PREFIX`` to a
    # local tessdata dir. If only the first is set we keep --no-ocr
    # and emit a clear warning.
    ocr_opt_in = (os.environ.get(config.LITEPARSE_ENABLE_OCR_ENV, "")
                   .strip().lower() in ("1", "true", "yes", "on"))
    tessdata_set = bool(os.environ.get(
        config.LITEPARSE_TESSDATA_PREFIX_ENV, ""
    ).strip())
    if ocr_opt_in and tessdata_set:
        # Operator deliberately re-enabled; drop --no-ocr from defaults.
        flags = [f for f in flags if f != "--no-ocr"]
    elif ocr_opt_in and not tessdata_set:
        warnings.warn(
            f"[liteparse] {config.LITEPARSE_ENABLE_OCR_ENV}=1 but "
            f"{config.LITEPARSE_TESSDATA_PREFIX_ENV} is not set. "
            f"Keeping --no-ocr because tesseract.js would otherwise "
            f"phone home for language data. Either set "
            f"{config.LITEPARSE_TESSDATA_PREFIX_ENV} to a local "
            f"tessdata dir, or remove the OCR opt-in."
        )

    n_pages = _page_count(pdf_path)
    t_budget = timeout or max(
        config.LITEPARSE_TIMEOUT_MIN,
        float(n_pages) * config.LITEPARSE_TIMEOUT_PER_PAGE,
    )

    # ``lit parse --output`` takes a FILE path (verified via
    # ``lit parse --help`` on v1.5.3 — NOT a directory like our earlier
    # code assumed). Write the raw bundled output into the per-PDF
    # cache dir, then split into per-page files below.
    raw_output_file = os.path.join(
        cache_dir, config.LITEPARSE_RAW_OUTPUT_NAME,
    )
    cmd = [
        binary, "parse",
        pdf_path,
        "--output", raw_output_file,
        *flags,
    ]

    if verbose:
        print(f"[liteparse] running: {' '.join(cmd)}")
        print(f"[liteparse] timeout={t_budget:.0f}s, pages~{n_pages}")

    # ── Run ─────────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True, text=True,
            timeout=t_budget,
            env=_child_env(),
        )
    except subprocess.TimeoutExpired as exc:
        result.status     = "timeout"
        result.error      = f"lit parse timed out after {t_budget:.0f}s"
        result.stderr_tail = (exc.stderr or "")[-1024:] if exc.stderr else ""
        result.elapsed_sec = time.perf_counter() - t0
        warnings.warn(f"[liteparse] {result.error}")
        return result
    except FileNotFoundError:
        # Race: binary disappeared between resolved_binary_path() and now.
        result.status = "binary_missing"
        result.error  = "lit binary no longer reachable"
        return result
    except Exception as exc:
        result.status     = "parse_error"
        result.error      = f"subprocess crashed: {exc}"
        result.elapsed_sec = time.perf_counter() - t0
        return result

    result.elapsed_sec = time.perf_counter() - t0
    result.stderr_tail = (proc.stderr or "")[-1024:]

    if proc.returncode != 0:
        result.status = "exit_code"
        result.error  = (
            f"lit parse exit {proc.returncode}: "
            f"{(proc.stderr or proc.stdout or '').strip()[:512]}"
        )
        warnings.warn(f"[liteparse] {result.error}")
        return result

    # ── Split the single output file into per-page JSON ─────────────────────
    # v1.5.3 writes one JSON document to --output. It's usually shaped
    # as either ``{"pages": [...]}`` or a bare ``[page, page, ...]``
    # array. We split each page into its own file so vision_gate and
    # the parser layer can read per-page without parsing 327 pages of
    # JSON on every gate decision.
    page_files = _split_raw_output(raw_output_file, cache_dir)

    # Fall back to legacy enumeration (older versions wrote per-page
    # files directly) when split returns nothing.
    if not page_files:
        page_files = _enumerate_cache(cache_dir, pages)
        if not page_files:
            page_files = _split_jsonl_if_present(cache_dir, proc.stdout)

    if not page_files:
        result.status = "parse_error"
        result.error  = (
            f"lit parse returned 0 but no per-page output could be parsed "
            f"from {raw_output_file}"
        )
        return result

    _write_manifest(cache_dir, list(page_files.keys()))

    # Apply explicit pages filter (LiteParse's --target-pages already
    # restricted what it produced; this is for the case where the
    # caller passed ``pages=`` but we ran on the full PDF).
    if pages:
        page_files = {p: f for p, f in page_files.items() if p in pages}

    result.page_files = page_files
    return result


# ── Internal helpers ─────────────────────────────────────────────────────────

def _child_env() -> dict[str, str]:
    env = {
        **os.environ,
        "PYTHONIOENCODING":        "utf-8",
        "PYTHONUTF8":              "1",
        "LITEPARSE_NONINTERACTIVE": "1",
    }
    return env


def _pdf_signature(pdf_path: str) -> str | None:
    """Hash of (path, size, mtime). None when PDF can't be stat'd."""
    try:
        st = os.stat(pdf_path)
    except OSError:
        return None
    parts = []
    for key in config.PDF_CACHE_KEY_PARTS:
        if key == "size":
            parts.append(str(st.st_size))
        elif key == "mtime":
            parts.append(f"{st.st_mtime:.3f}")
    raw = "|".join([os.path.abspath(pdf_path), *parts])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _page_count(pdf_path: str) -> int:
    """Best-effort page count via PyMuPDF. Falls back to 1 on failure."""
    try:
        import fitz  # noqa: PLC0415
        doc = fitz.open(pdf_path)
        try:
            return len(doc)
        finally:
            doc.close()
    except Exception:
        return 1


def _cache_complete(cache_dir: str) -> bool:
    """True when the cache dir contains a manifest stamped after a clean run."""
    manifest = os.path.join(cache_dir, "_done.json")
    return os.path.isfile(manifest)


def _enumerate_cache(
    cache_dir: str, pages: list[int] | None,
) -> dict[int, str]:
    """Find page_NNN.json files in ``cache_dir``; filter by ``pages``."""
    out: dict[int, str] = {}
    if not os.path.isdir(cache_dir):
        return out
    wanted = set(pages) if pages else None
    for name in os.listdir(cache_dir):
        if not name.startswith("page_") or not name.endswith(".json"):
            continue
        try:
            page_num = int(name[5:-5])
        except ValueError:
            continue
        if wanted is not None and page_num not in wanted:
            continue
        out[page_num] = os.path.join(cache_dir, name)
    return out


def _split_raw_output(
    raw_output_file: str, cache_dir: str,
) -> dict[int, str]:
    """Split LiteParse's single-file JSON output into per-page files.

    v1.5.3 emits one JSON document. Common top-level shapes:

      - ``{"pages": [{...}, {...}], "metadata": {...}}``
      - ``[{"page": 1, ...}, {"page": 2, ...}]``
      - ``{"page": 1, ...}`` for a single-page input

    For each top-level page object, write
    ``<cache_dir>/page_NNN.json``. Returns ``{page_num: path}``.

    Returns an empty dict when the file is missing or unparseable —
    caller falls through to the legacy enumeration logic.
    """
    if not os.path.isfile(raw_output_file):
        return {}
    try:
        with open(raw_output_file, encoding="utf-8") as f:
            payload = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        warnings.warn(
            f"[liteparse] cannot parse {raw_output_file}: {exc}"
        )
        return {}

    # Normalise to a list of per-page dicts.
    pages: list[dict]
    if isinstance(payload, list):
        pages = [p for p in payload if isinstance(p, dict)]
    elif isinstance(payload, dict):
        for key in ("pages", "items", "results", "documents"):
            if key in payload and isinstance(payload[key], list):
                pages = [p for p in payload[key] if isinstance(p, dict)]
                break
        else:
            # Single-page object — treat as a list of one.
            pages = [payload] if "page" in payload or "blocks" in payload \
                                 or "items" in payload else []
    else:
        return {}

    if not pages:
        return {}

    out: dict[int, str] = {}
    for i, page in enumerate(pages, start=1):
        # Prefer the page's declared page number; fall back to index.
        page_num = (page.get("page") or page.get("page_number")
                    or page.get("pageNum") or page.get("index") or i)
        try:
            page_num = int(page_num)
        except (TypeError, ValueError):
            page_num = i
        # Stash the page number on the document for downstream parsers
        # that key on it.
        page.setdefault("page", page_num)
        out_path = os.path.join(cache_dir, f"page_{page_num:03d}.json")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(page, f, ensure_ascii=False, indent=2)
            out[page_num] = out_path
        except OSError as exc:
            warnings.warn(f"[liteparse] write {out_path} failed: {exc}")
    return out


def _split_jsonl_if_present(
    cache_dir: str, stdout: str,
) -> dict[int, str]:
    """Fallback for LiteParse versions that emit one JSON-Lines blob.

    Looks for ``output.jsonl`` or ``out.jsonl`` in ``cache_dir`` OR uses
    ``stdout`` as the source. Splits into ``page_NNN.json`` files and
    writes a manifest so the next call hits the cache.
    """
    sources: list[str] = []
    for cand in ("output.jsonl", "out.jsonl", "output.json"):
        p = os.path.join(cache_dir, cand)
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as f:
                    sources.append(f.read())
            except Exception:
                continue
    if stdout and not sources:
        sources.append(stdout)
    if not sources:
        return {}

    out: dict[int, str] = {}
    for src in sources:
        for line in src.splitlines():
            line = line.strip()
            if not line or line[0] not in "{[":
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Try common page-number keys; fall back to len(out)+1.
            page_num = (obj.get("page") or obj.get("page_number")
                        or obj.get("pageNum") or len(out) + 1)
            try:
                page_num = int(page_num)
            except (TypeError, ValueError):
                continue
            out_path = os.path.join(cache_dir,
                                     f"page_{page_num:03d}.json")
            try:
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(obj, f, ensure_ascii=False, indent=2)
                out[page_num] = out_path
            except Exception:
                continue

    if out:
        _write_manifest(cache_dir, list(out.keys()))
    return out


def _sanitise_flags(flags: list[str]) -> list[str]:
    """Drop flags not in ``config.SUPPORTED_LIT_FLAGS``.

    Treats ``["--flag", "value"]`` as a pair when ``--flag`` is in the
    supported set.
    """
    out: list[str] = []
    i = 0
    while i < len(flags):
        token = flags[i]
        if token in config.SUPPORTED_LIT_FLAGS:
            out.append(token)
            # Consume a value-style next token unless it looks like another flag.
            if i + 1 < len(flags) and not flags[i + 1].startswith("--"):
                out.append(flags[i + 1])
                i += 2
                continue
        i += 1
    return out


def _write_manifest(cache_dir: str, pages: list[int]) -> None:
    """Drop a tiny manifest so ``_cache_complete`` returns True next time."""
    try:
        with open(os.path.join(cache_dir, "_done.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"pages": sorted(pages),
                       "page_count": len(pages),
                       "version":    1}, f, indent=2)
    except Exception:
        pass


__all__ = [
    "LiteParseResult",
    "is_available",
    "binary_version",
    "run_liteparse",
]
