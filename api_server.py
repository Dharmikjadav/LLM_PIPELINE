"""
FastAPI server for the PageIndex RAG system — LAN-accessible, fully offline.

Session-isolated. Delegates to ``run_pipeline.py`` and ``query.py`` via
subprocess, using the existing ``--corpus-dir`` contract so each session's
outputs land in ``sessions/{session_id}/corpus/`` and the global
``output/`` / ``table_engine/output/`` / ``vision_engine/output/`` folders
are never touched.

Endpoints
─────────
    GET    /                                root info
    GET    /health                          liveness + counts
    POST   /start_session                   -> {"session_id"}
    POST   /upload_pdf  (multipart form)    -> {"session_id","doc_id","job_id","status"}
    GET    /status/{session_id}             -> {"jobs","ready_docs",...}
    POST   /query  (form)                   -> {"answer","source","confidence"}
    POST   /generate  (json)                -> raw Ollama pass-through (no RAG)
    DELETE /end_session/{session_id}        -> {"deleted": true}

Run
───
    pip install -r api_requirements.txt
    python api_server.py

LAN access
──────────
- Server binds to 0.0.0.0 (all interfaces) by default — DO NOT open
  http://0.0.0.0:8000 in a browser; that's the bind address, not a
  connect address. Use http://localhost:8000 from this machine OR
  http://<LAN_IP>:8000 from any other LAN device. The startup banner
  prints the exact URLs.
- Windows: an inbound rule named ``PageIndexRAG-{PORT}`` is added
  automatically (UAC prompt may appear). If denied, the printed
  ``netsh`` command can be run from an elevated terminal.
- Linux: ``sudo ufw allow <port>/tcp`` is attempted; falls back to
  printing the command on failure.
- LAN-only by default: only requests from RFC1918 / link-local / loopback
  IPs are accepted. Set ``ALLOW_PUBLIC=1`` to disable the filter.
- Optional auth: set ``API_KEY=<secret>`` env var; clients must send
  ``X-API-Key: <secret>``. ``/``, ``/health``, and ``/docs`` stay public
  so clients can probe.

Environment variables
─────────────────────
    API_HOST=0.0.0.0
    API_PORT=8002              (auto-falls-through to next free port)
    API_KEY=                    (optional shared secret)
    ALLOW_PUBLIC=0              (1 to disable LAN-only filter)
    SKIP_FIREWALL=0             (1 to skip the auto firewall step)
    SESSION_TTL_SECONDS=3600
    CLEANUP_INTERVAL_SECONDS=300
    OLLAMA_HOST=http://localhost:11434
    API_TEXT_MODEL=qwen3.5:9b
    API_PIPELINE_MODEL=qwen3.5:9b
    API_VISION_MODEL=qwen2.5vl:3b
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid

# ── Activate offline guards BEFORE any heavy import ──────────────────────────
# Mirrors the pattern in run_pipeline.py + query.py. Without this, an
# import of optional providers from a request handler could phone home
# (huggingface_hub probes, litellm telemetry, etc.) even though the
# subprocesses we spawn self-protect.
from lib.offline_guard import activate_offline_mode  # noqa: E402
activate_offline_mode()
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from ipaddress import ip_address, ip_network
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ── Configuration ───────────────────────────────────────────────────────────
ROOT_DIR     = Path(__file__).resolve().parent
SESSIONS_DIR = ROOT_DIR / "sessions"
SESSIONS_DIR.mkdir(exist_ok=True)

API_HOST     = os.environ.get("API_HOST", "0.0.0.0")
API_PORT     = int(os.environ.get("API_PORT", "8002"))
API_KEY      = (os.environ.get("API_KEY", "").strip()) or None
ALLOW_PUBLIC = os.environ.get("ALLOW_PUBLIC", "0") in ("1", "true", "yes", "on")
SKIP_FIREWALL = os.environ.get("SKIP_FIREWALL", "0") in ("1", "true", "yes", "on")

SESSION_TTL_SECONDS      = int(os.environ.get("SESSION_TTL_SECONDS", 3600))
CLEANUP_INTERVAL_SECONDS = int(os.environ.get("CLEANUP_INTERVAL_SECONDS", 300))

# Max concurrent pipeline subprocesses. Default 1 — one heavy pipeline at
# a time. On a 16 GB box, two parallel pipelines crashed natively
# (STATUS_HEAP_CORRUPTION 0xC0000374 in Ghostscript / MuPDF under
# memory pressure). Bump only on 32+ GB boxes with proven headroom.
MAX_CONCURRENT_PIPELINES = max(1, int(os.environ.get("MAX_CONCURRENT_PIPELINES", "1")))

DEFAULT_TEXT_MODEL   = os.environ.get("API_TEXT_MODEL",     "qwen3.5:9b")
# Pipeline indexing model (hierarchy_detector + tree_index summaries).
# Trade-off: qwen3.5:9b emits cleaner JSON so the TOC-first builder
# (pageindex_core) succeeds more often, but a 200+ page PDF on a 16 GB
# box takes 30-60 min on stage 3 alone. qwen2.5:3b is ~3-4× faster; if
# its JSON output trips json_repair, run_pipeline.py:379 falls back to
# the heading-based tree automatically (same on-disk shape, slightly
# lower-quality structure). Override either direction with
# API_PIPELINE_MODEL=qwen3.5:9b for max quality.
DEFAULT_TREE_MODEL   = os.environ.get("API_PIPELINE_MODEL", "qwen2.5:3b")
# Vision model for chart/image extraction. ``qwen2.5vl:3b`` is the
# project default after the Phase B rework — fits ~85% on a 16 GB GPU
# (~11 GB footprint), produces structured ``categories[].items[]`` JSON
# suitable for dashboards and tables, ~9 s/page. ``qwen2.5vl:7b`` gives
# sharper extraction (~13/15 vs 10/15 KPI recall on a Divi's dashboard
# probe) but spills 21% to CPU on 16 GB cards (14 GB load) and runs
# ~3x slower per page. Set API_VISION_MODEL=qwen2.5vl:7b on 24 GB+
# hardware; set =moondream only for chart-only docs where you don't
# need structured KPI extraction (moondream returns empty categories
# on dashboard pages).
DEFAULT_VISION_MODEL = os.environ.get("API_VISION_MODEL",   "qwen2.5vl:3b")

# ── Pipeline stage toggles (read once at import) ─────────────────────────────
# These control which optional stages run_pipeline.py executes on every
# /upload_pdf. Each is a User-scope env var; per-upload form fields can
# override per-call. The bool parser accepts 1/true/yes/on (case-insensitive).
def _envbool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")

# LiteParse — Node.js subprocess parser. When True, run_pipeline.py is
# invoked with --use-liteparse, which implies --use-region-router with
# detector=liteparse. Requires the `lit` CLI installed via
# `npm install -g @llamaindex/liteparse` AND either LITEPARSE_BIN set
# in env OR the npm global bin dir on PATH. When LiteParse is absent,
# the pipeline falls back to the heuristic region detector with a
# warning (flag is safe to leave on).
API_USE_LITEPARSE     = _envbool("API_USE_LITEPARSE")

# Region router — layered layout detection + region typing. Independent
# of LiteParse but typically used together (LiteParse is the highest-
# quality detector).
API_USE_REGION_ROUTER = _envbool("API_USE_REGION_ROUTER")

# Block index — hierarchical block-level PageIndex. Required for the
# block-level retrieval path in the QA engine.
API_USE_BLOCK_INDEX   = _envbool("API_USE_BLOCK_INDEX")

# Block-index chunk file — emit chunks.json alongside blocks.json.
# Useful when the QA path uses layout-aware chunked retrieval.
API_BLOCK_INDEX_CHUNK = _envbool("API_BLOCK_INDEX_CHUNK")

# OLLAMA_HOST is a CONNECT URL, not a bind address. Normalise whatever the
# env var holds into ``http://<host>:<port>`` so a value like ``0.0.0.0``
# or ``192.168.1.5`` still produces a working client URL. The pipeline
# subprocesses receive the normalised value via --ollama-host.
def _normalize_ollama_host(value: str) -> str:
    v = (value or "").strip().rstrip("/") or "http://localhost:11434"
    if not v.startswith(("http://", "https://")):
        v = "http://" + v
    # Replace 0.0.0.0 with localhost — 0.0.0.0 is unroutable as a
    # destination on Windows and most Unix stacks.
    v = v.replace("//0.0.0.0", "//localhost", 1)
    # Append default Ollama port if missing.
    after_scheme = v.split("//", 1)[1]
    host_port = after_scheme.split("/", 1)[0]
    if ":" not in host_port:
        v = v.split("//", 1)[0] + "//" + host_port + ":11434" \
            + (("/" + after_scheme.split("/", 1)[1]) if "/" in after_scheme else "")
    return v


OLLAMA_HOST = _normalize_ollama_host(os.environ.get("OLLAMA_HOST", "http://localhost:11434"))

PYTHON_BIN      = sys.executable
RUN_PIPELINE_PY = ROOT_DIR / "run_pipeline.py"
QUERY_PY        = ROOT_DIR / "query.py"

# Force the child Python interpreter to use UTF-8 for stdout/stderr.
# Without this, on Windows the subprocess sees its stdout as a PIPE,
# Python falls back to the OS default codec (cp1252), and the very
# first ``print()`` containing a non-Latin-1 char (``→``, ``─``,
# em-dash, etc.) crashes with UnicodeEncodeError. ``run_pipeline.py``
# and ``query.py`` are full of these — without this env, every PDF
# upload fails in 0.3 s with rc=1 and a charmap traceback.
_CHILD_ENV: dict[str, str] = {
    **os.environ,
    "PYTHONIOENCODING":   "utf-8",
    "PYTHONUTF8":         "1",
    # Dump a C-level traceback to stderr on Windows fast-fail (e.g. native
    # PyMuPDF / Ghostscript heap-corruption crashes — STATUS_STACK_BUFFER_OVERRUN
    # 0xC0000409 / STATUS_HEAP_CORRUPTION 0xC0000374). Without this the OS
    # kills the child synchronously and Python prints nothing, leaving no
    # forensic record in _jobs/<job_id>.log. Honored at interpreter startup,
    # before any extension module is imported.
    "PYTHONFAULTHANDLER": "1",
}

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("pageindex.api")


# ── Network helpers ─────────────────────────────────────────────────────────
def get_lan_ip() -> str:
    """Return the primary LAN IPv4 of this machine.

    Uses the standard ``connect-to-elsewhere`` trick — no packet is sent;
    the OS resolves the source IP it would use for that route.
    Falls back to ``127.0.0.1`` when the machine is fully offline.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except Exception:
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except Exception:
            ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def is_port_free(port: int, host: str = "0.0.0.0") -> bool:
    """True if we can bind a TCP socket to ``(host, port)``."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def find_open_port(start: int, host: str = "0.0.0.0", attempts: int = 50) -> int:
    """Return the first free port >= ``start`` (within ``attempts``)."""
    for offset in range(attempts):
        port = start + offset
        if is_port_free(port, host):
            return port
    raise RuntimeError(f"no free port in [{start}, {start + attempts}) on {host}")


_PRIVATE_NETS = [
    ip_network("10.0.0.0/8"),
    ip_network("172.16.0.0/12"),
    ip_network("192.168.0.0/16"),
    ip_network("127.0.0.0/8"),
    ip_network("169.254.0.0/16"),
    ip_network("::1/128"),
    ip_network("fc00::/7"),
    ip_network("fe80::/10"),
]


def is_private_client(host: str | None) -> bool:
    if not host:
        return False
    try:
        addr = ip_address(host)
    except ValueError:
        return False
    return any(addr in net for net in _PRIVATE_NETS)


# ── Firewall configuration ──────────────────────────────────────────────────
def configure_firewall(port: int) -> tuple[bool, str]:
    """Try to allow inbound TCP on ``port``. Returns (success, message)."""
    if SKIP_FIREWALL:
        return False, "SKIP_FIREWALL=1 — firewall step skipped"

    sysname = platform.system()
    rule = f"PageIndexRAG-{port}"

    if sysname == "Windows":
        del_cmd = ["netsh", "advfirewall", "firewall", "delete", "rule",
                   f"name={rule}"]
        add_cmd = ["netsh", "advfirewall", "firewall", "add", "rule",
                   f"name={rule}",
                   "dir=in", "action=allow", "protocol=TCP",
                   f"localport={port}",
                   "profile=private,domain"]
        manual = " ".join(f'"{c}"' if " " in c else c for c in add_cmd)
        try:
            subprocess.run(del_cmd, capture_output=True, timeout=15)
            r = subprocess.run(add_cmd, capture_output=True, timeout=15, text=True)
            if r.returncode == 0:
                return True, f"Windows firewall: rule {rule!r} added on TCP {port}"
            err = (r.stderr or r.stdout or "").strip()
            return False, (
                f"Windows firewall add failed (rc={r.returncode}): {err}\n"
                f"  Run from an elevated PowerShell:\n  {manual}"
            )
        except FileNotFoundError:
            return False, f"netsh not found. Run manually:\n  {manual}"
        except Exception as exc:
            return False, f"firewall step crashed: {exc}\n  Run manually:\n  {manual}"

    if sysname == "Linux":
        cmd = ["sudo", "-n", "ufw", "allow", f"{port}/tcp"]
        manual = f"sudo ufw allow {port}/tcp"
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=15, text=True)
            if r.returncode == 0:
                return True, f"Linux ufw: allowed TCP {port}"
            return False, (
                f"ufw allow failed (rc={r.returncode}): "
                f"{(r.stderr or r.stdout).strip()}\n  Run manually:\n  {manual}"
            )
        except FileNotFoundError:
            return False, f"ufw not installed. Run manually:\n  {manual}"
        except Exception as exc:
            return False, f"firewall step crashed: {exc}\n  Run manually:\n  {manual}"

    return False, f"unsupported OS for auto-firewall: {sysname}"


# ── Per-session metadata locks ──────────────────────────────────────────────
_session_locks: dict[str, threading.Lock] = {}
_locks_mutex = threading.Lock()


def _lock_for(session_id: str) -> threading.Lock:
    with _locks_mutex:
        lk = _session_locks.get(session_id)
        if lk is None:
            lk = threading.Lock()
            _session_locks[session_id] = lk
        return lk


# ── Path helpers ────────────────────────────────────────────────────────────
_SESSION_ID_RE = re.compile(r"^[a-fA-F0-9]{32}$")


def _validate_session_id(session_id: str) -> None:
    if not _SESSION_ID_RE.match(session_id or ""):
        raise HTTPException(400, f"invalid session_id: {session_id!r}")


def _session_path(session_id: str) -> Path:
    _validate_session_id(session_id)
    p = (SESSIONS_DIR / session_id).resolve()
    if SESSIONS_DIR.resolve() not in p.parents and p != SESSIONS_DIR.resolve():
        raise HTTPException(400, "invalid session path")
    return p


def _require_session(session_id: str) -> Path:
    p = _session_path(session_id)
    if not p.is_dir() or not (p / "metadata.json").is_file():
        raise HTTPException(404, f"session not found: {session_id}")
    return p


def _load_metadata(session_id: str) -> dict[str, Any]:
    path = _session_path(session_id) / "metadata.json"
    if not path.is_file():
        raise HTTPException(404, f"session not found: {session_id}")
    with _lock_for(session_id):
        return json.loads(path.read_text(encoding="utf-8"))


def _save_metadata(session_id: str, meta: dict[str, Any]) -> None:
    path = _session_path(session_id) / "metadata.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock_for(session_id):
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)


def _modify_metadata(session_id: str, mutate) -> dict[str, Any]:
    """Atomic load-modify-save under the per-session lock.

    Use this whenever multiple threads may be updating the same
    metadata.json — it eliminates the read-then-clobber race where a
    second writer's `_save_metadata` overwrites a first writer's update
    that arrived between the second writer's load and save.

    ``mutate(meta)`` is called with the loaded dict and may modify it
    in place (return value ignored). Returns the saved dict.
    """
    path = _session_path(session_id) / "metadata.json"
    if not path.is_file():
        raise HTTPException(404, f"session not found: {session_id}")
    with _lock_for(session_id):
        meta = json.loads(path.read_text(encoding="utf-8"))
        mutate(meta)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)
    return meta


def _touch_session(session_id: str) -> None:
    try:
        _modify_metadata(
            session_id,
            lambda m: m.__setitem__(
                "last_accessed",
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    except Exception:
        pass


def _slugify(name: str) -> str:
    base = Path(name).stem.lower()
    safe = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    return safe[:60] or "doc"


# ── Job tracking (Popen handles, in-memory only) ────────────────────────────
_jobs_runtime: dict[str, dict[str, Any]] = {}
_jobs_mutex = threading.Lock()

# ── Pipeline queue (FIFO, single worker by default) ─────────────────────────
# Producer: /upload_pdf enqueues a _PipelineJob and returns immediately.
# Consumer: _pipeline_worker_loop pulls one job at a time, runs the
# subprocess + wait(), then loops. Guarantees at most
# MAX_CONCURRENT_PIPELINES active pipeline processes — eliminates the
# native heap corruption we saw when two ran in parallel on a 16 GB box.

@dataclass
class _PipelineJob:
    """One queued indexing job. Consumed by ``_pipeline_worker_loop``."""

    job_id:      str
    session_id:  str
    doc_id:      str
    pdf_path:    Path
    corpus_dir:  Path
    log_path:    Path
    cmd:         list[str]
    enqueued_at: str
    enqueued_perf: float = field(default_factory=time.perf_counter)


_pipeline_queue:    "queue.Queue[_PipelineJob]" = queue.Queue()
_queue_order:       list[str] = []                   # job_ids in FIFO order
_queue_lock         = threading.Lock()
_pipeline_stop      = threading.Event()
_pipeline_workers:  list[threading.Thread] = []


def _fmt_dur(seconds: float | int | None) -> str:
    """Render a duration as ``2.4s`` / ``1m42s`` / ``1h05m12s`` for logs."""
    if seconds is None:
        return "?"
    s = float(seconds)
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        m, s = divmod(int(s), 60)
        return f"{m}m{s:02d}s"
    h, rem = divmod(int(s), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def _enqueue_pipeline(
    session_id: str,
    doc_id: str,
    pdf_path: Path,
    corpus_dir: Path,
    extract_images: bool = False,
    enable_vision: bool = False,
    *,
    upload_entry: dict | None = None,
    use_liteparse:     bool | None = None,
    use_region_router: bool | None = None,
    use_block_index:   bool | None = None,
    block_index_chunk: bool | None = None,
) -> str:
    """Build a _PipelineJob, write metadata atomically, push to queue.

    All metadata writes happen BEFORE ``queue.put`` so the worker thread
    can never race with us. ``upload_entry`` (if given) is appended to
    ``meta['uploads']`` in the SAME save as the new jobs entry — there is
    no second metadata write from the /upload_pdf handler, which used to
    clobber the worker's "running" update.

    Returns the job_id. The worker picks it up in FIFO order and calls
    ``_run_one_pipeline`` when the previous job finishes ALL stages.
    """
    job_id  = uuid.uuid4().hex
    log_dir = corpus_dir / "_jobs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job_id}.log"

    # Normalise to forward slashes — run_pipeline.py and downstream modules
    # build per-unit subpaths via string concatenation with "/", so passing a
    # backslash-form Windows path produces mixed-separator strings like
    # "C:\\...\\corpus/unit_1\\hierarchy_detector/hierarchy.json". Path
    # operations are immune, but dict-key lookups and glob patterns aren't.
    cmd = [
        PYTHON_BIN, str(RUN_PIPELINE_PY),
        "--pdf_path",     pdf_path.as_posix(),
        "--corpus-dir",   corpus_dir.as_posix(),
        "--doc-id",       doc_id,
        "--text-model",   DEFAULT_TREE_MODEL,
        "--vision-model", DEFAULT_VISION_MODEL,
        "--extract-tables",
        "--ollama-host",  OLLAMA_HOST,
        "--verbose",
    ]
    if enable_vision:
        cmd.append("--auto-vision")
    else:
        cmd.append("--no-vision")
    if not extract_images:
        cmd.append("--no-images")

    # Pipeline stage toggles — per-call value overrides env-var default.
    # ``None`` (the upload didn't pass the field) means use the env default.
    eff_use_liteparse     = (use_liteparse     if use_liteparse     is not None
                              else API_USE_LITEPARSE)
    eff_use_region_router = (use_region_router if use_region_router is not None
                              else API_USE_REGION_ROUTER)
    eff_use_block_index   = (use_block_index   if use_block_index   is not None
                              else API_USE_BLOCK_INDEX)
    eff_block_index_chunk = (block_index_chunk if block_index_chunk is not None
                              else API_BLOCK_INDEX_CHUNK)
    if eff_use_liteparse:
        cmd.append("--use-liteparse")
    if eff_use_region_router and not eff_use_liteparse:
        # --use-liteparse already implies --use-region-router in
        # run_pipeline.py; don't double-flag.
        cmd.append("--use-region-router")
    if eff_use_block_index:
        cmd.append("--use-block-index")
    if eff_block_index_chunk:
        cmd.append("--block-index-chunk")

    enqueued_at = datetime.now(timezone.utc).isoformat()
    job = _PipelineJob(
        job_id=job_id,
        session_id=session_id,
        doc_id=doc_id,
        pdf_path=pdf_path,
        corpus_dir=corpus_dir,
        log_path=log_path,
        cmd=cmd,
        enqueued_at=enqueued_at,
    )

    # ── Atomic metadata write under the per-session lock ──
    # Hold _lock_for(session_id) for the whole load/modify/save so the
    # worker thread (which also load/modifies/saves) cannot interleave.
    path = _session_path(session_id) / "metadata.json"
    with _lock_for(session_id):
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta.setdefault("jobs", {})
        meta["jobs"][job_id] = {
            "doc_id":       doc_id,
            "pdf_filename": pdf_path.name,
            "status":       "queued",
            "enqueued_at":  enqueued_at,
            "log_path":     str(log_path.relative_to(ROOT_DIR)),
            "command":      cmd,
        }
        if upload_entry is not None:
            meta.setdefault("uploads", []).append({
                **upload_entry,
                "job_id":      job_id,
                "uploaded_at": enqueued_at,
            })
        meta["last_accessed"] = enqueued_at
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        tmp.replace(path)

    # NOW it's safe for the worker to grab this — the metadata is already
    # complete and any subsequent write the worker does will just promote
    # status from "queued" to "running" without conflicting.
    with _queue_lock:
        _queue_order.append(job_id)
    _pipeline_queue.put(job)

    pos = _queue_position(job_id)
    log.info("pipeline job %s enqueued pos=%d doc_id=%s pdf=%s",
             job_id[:8], pos, doc_id, pdf_path.name)
    return job_id


def _queue_position(job_id: str) -> int:
    """1-based position in the queue, or 0 if not queued."""
    with _queue_lock:
        try:
            return _queue_order.index(job_id) + 1
        except ValueError:
            return 0


def _queue_size() -> int:
    with _queue_lock:
        return len(_queue_order)


def _drop_from_queue(job_id: str) -> bool:
    """Remove a queued job from both the order list and the queue itself.

    queue.Queue has no remove() — we drain into a list, drop the target,
    then re-enqueue everything else. Safe because only the worker reads
    from _pipeline_queue and we hold _queue_lock for the whole rebuild.
    """
    with _queue_lock:
        if job_id not in _queue_order:
            return False
        _queue_order.remove(job_id)
        kept: list[_PipelineJob] = []
        try:
            while True:
                j = _pipeline_queue.get_nowait()
                if j.job_id != job_id:
                    kept.append(j)
                _pipeline_queue.task_done()
        except queue.Empty:
            pass
        for j in kept:
            _pipeline_queue.put(j)
    return True


def _pipeline_worker_loop(worker_idx: int) -> None:
    """Long-lived consumer: pull jobs FIFO and run them one at a time."""
    log.info("pipeline worker #%d started", worker_idx)
    while not _pipeline_stop.is_set():
        try:
            job = _pipeline_queue.get(timeout=1.0)
        except queue.Empty:
            continue
        try:
            with _queue_lock:
                if job.job_id in _queue_order:
                    _queue_order.remove(job.job_id)
            # If the user cancelled this job between enqueue and pickup,
            # the metadata status will be "cancelled" — skip it.
            try:
                m = _load_metadata(job.session_id)
                cur_status = (m.get("jobs", {}).get(job.job_id, {}) or {}
                              ).get("status")
                if cur_status in ("cancelled", "failed", "completed"):
                    log.info("pipeline job %s skipped (status=%s)",
                             job.job_id[:8], cur_status)
                    continue
            except HTTPException:
                # Session was deleted while job was queued.
                log.info("pipeline job %s skipped (session gone)", job.job_id[:8])
                continue
            _run_one_pipeline(job)
        finally:
            _pipeline_queue.task_done()
    log.info("pipeline worker #%d exiting", worker_idx)


def _run_one_pipeline(job: _PipelineJob) -> None:
    """Spawn the pipeline subprocess for one queued job and wait for it."""
    # Single try/finally guarantees log_fh is closed on every exit path,
    # including unexpected errors between Popen and proc.wait().
    log_fh = open(job.log_path, "wb")
    try:
        try:
            proc = subprocess.Popen(
                job.cmd, stdout=log_fh, stderr=subprocess.STDOUT,
                cwd=str(ROOT_DIR), close_fds=True,
                env=_CHILD_ENV,           # UTF-8 stdout — see _CHILD_ENV comment
            )
        except Exception as exc:
            log.error("pipeline job %s failed to launch: %s", job.job_id[:8], exc)
            def _mark_launch_failed(m: dict) -> None:
                j = m.get("jobs", {}).get(job.job_id)
                if j is not None:
                    j["status"]      = "failed"
                    j["return_code"] = -1
                    j["error"]       = f"failed to launch: {exc}"
                    j["finished_at"] = datetime.now(timezone.utc).isoformat()
            try:
                _modify_metadata(job.session_id, _mark_launch_failed)
            except Exception:
                pass
            return

        started_perf = time.perf_counter()
        started_at = datetime.now(timezone.utc).isoformat()
        queue_wait = started_perf - job.enqueued_perf

        # Promote queued → running in metadata + register with _jobs_runtime.
        def _promote_to_running(m: dict) -> None:
            j = m.get("jobs", {}).get(job.job_id)
            if j is not None:
                j["status"]             = "running"
                j["started_at"]         = started_at
                j["pid"]                = proc.pid
                j["queue_wait_seconds"] = round(queue_wait, 2)
                j["queue_wait_human"]   = _fmt_dur(queue_wait)

        try:
            _modify_metadata(job.session_id, _promote_to_running)
        except Exception:
            pass
        with _jobs_mutex:
            _jobs_runtime[job.job_id] = {
                "proc": proc, "started_perf": started_perf,
            }
        log.info("pipeline job %s started pid=%s doc_id=%s pdf=%s queue_wait=%s",
                 job.job_id[:8], proc.pid, job.doc_id, job.pdf_path.name,
                 _fmt_dur(queue_wait))

        # Block this worker thread until the subprocess finishes.
        rc = proc.wait()
        duration = time.perf_counter() - started_perf
        finished_at = datetime.now(timezone.utc).isoformat()

        def _finalize(m: dict) -> None:
            j = m.get("jobs", {}).get(job.job_id)
            if j is not None:
                j["status"]           = "completed" if rc == 0 else "failed"
                j["return_code"]      = rc
                j["finished_at"]      = finished_at
                j["duration_seconds"] = round(duration, 2)
                j["duration_human"]   = _fmt_dur(duration)
                if rc == 0:
                    ready = m.setdefault("ready_docs", [])
                    if job.doc_id not in ready:
                        ready.append(job.doc_id)
            m["last_accessed"] = finished_at

        try:
            _modify_metadata(job.session_id, _finalize)
        except Exception:
            pass
        with _jobs_mutex:
            _jobs_runtime.pop(job.job_id, None)
        log.info("pipeline job %s exited rc=%s doc_id=%s duration=%s",
                 job.job_id[:8], rc, job.doc_id, _fmt_dur(duration))
    finally:
        try:
            log_fh.close()
        except Exception:
            pass


def _kill_job(job_id: str) -> None:
    with _jobs_mutex:
        entry = _jobs_runtime.pop(job_id, None)
    if not entry:
        return
    proc: subprocess.Popen = entry["proc"]
    if proc.poll() is None:
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:
            pass


def _has_running_jobs(meta: dict[str, Any]) -> bool:
    return any(j.get("status") == "running"
               for j in (meta.get("jobs") or {}).values())


# ── Background cleanup worker ───────────────────────────────────────────────
_cleanup_stop = threading.Event()


def _cleanup_loop() -> None:
    while not _cleanup_stop.is_set():
        try:
            now = time.time()
            for d in SESSIONS_DIR.iterdir():
                if not d.is_dir():
                    continue
                meta_path = d / "metadata.json"
                if not meta_path.is_file():
                    try:
                        if (now - d.stat().st_mtime) > SESSION_TTL_SECONDS:
                            shutil.rmtree(d, ignore_errors=True)
                    except Exception:
                        pass
                    continue
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if _has_running_jobs(meta):
                    continue
                last = meta.get("last_accessed") or meta.get("created_at")
                try:
                    age = now - datetime.fromisoformat(last).timestamp()
                except Exception:
                    age = now - meta_path.stat().st_mtime
                if age > SESSION_TTL_SECONDS:
                    sid = d.name
                    shutil.rmtree(d, ignore_errors=True)
                    with _locks_mutex:
                        _session_locks.pop(sid, None)
                    log.info("cleanup: removed session %s (age=%.0fs)", sid, age)
        except Exception as exc:
            log.warning("cleanup loop error: %s", exc)
        _cleanup_stop.wait(CLEANUP_INTERVAL_SECONDS)


# ── FastAPI app + middleware ────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Start the cleanup worker.
    t = threading.Thread(target=_cleanup_loop, daemon=True, name="session-cleanup")
    t.start()
    log.info("session cleanup worker started (TTL=%ds, interval=%ds)",
             SESSION_TTL_SECONDS, CLEANUP_INTERVAL_SECONDS)

    # Start the pipeline workers (default 1). All uploads serialise through
    # this one worker — guarantees no native heap-corruption from two
    # parallel pipelines blowing past the 16 GB box's resources.
    for i in range(MAX_CONCURRENT_PIPELINES):
        w = threading.Thread(
            target=_pipeline_worker_loop, args=(i + 1,),
            daemon=True, name=f"pipeline-worker-{i+1}",
        )
        w.start()
        _pipeline_workers.append(w)
    log.info("pipeline worker(s) started (count=%d)", MAX_CONCURRENT_PIPELINES)

    try:
        yield
    finally:
        _cleanup_stop.set()
        _pipeline_stop.set()
        # Kill any in-flight subprocess; queued jobs die when their
        # workers exit at the next 1-second poll.
        for j_id in list(_jobs_runtime.keys()):
            _kill_job(j_id)
        log.info("server shutdown — killed in-flight jobs, "
                 "queued jobs dropped (queue_size was %d)", _queue_size())


app = FastAPI(
    title="PageIndex RAG API",
    version="1.0.0",
    description="Session-isolated, fully offline PDF Q&A over Ollama.",
    lifespan=lifespan,
)

# CORS — open to any origin. Real access control is the LAN-only filter
# below + optional API key. CORS just stops browsers from refusing the
# response when accessed from a different LAN host.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Endpoints that bypass auth + LAN check (so clients can probe).
_PUBLIC_PATHS = {"/", "/health", "/openapi.json", "/docs", "/redoc"}


@app.middleware("http")
async def access_control(request: Request, call_next):
    """LAN-only gate + optional API key + per-request access log."""
    t0 = time.perf_counter()
    client_host = request.client.host if request.client else None
    path = request.url.path

    is_public = path in _PUBLIC_PATHS or path.startswith("/docs") \
        or path.startswith("/openapi") or path.startswith("/redoc")

    if request.method != "OPTIONS" and not is_public:
        if not ALLOW_PUBLIC and not is_private_client(client_host):
            log.warning("blocked non-LAN client %s -> %s %s",
                        client_host, request.method, path)
            return JSONResponse(
                {"detail": f"access denied for non-LAN client {client_host!r}"},
                status_code=403,
            )
        if API_KEY:
            sent = request.headers.get("x-api-key", "")
            if sent != API_KEY:
                log.warning("bad/missing API key from %s -> %s %s",
                            client_host, request.method, path)
                return JSONResponse(
                    {"detail": "missing or invalid X-API-Key header"},
                    status_code=401,
                )

    response = await call_next(request)
    dur_ms = (time.perf_counter() - t0) * 1000
    log.info("%s %s %s %.0fms <- %s",
             request.method, path, response.status_code, dur_ms, client_host)
    return response


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/")
def root() -> dict[str, Any]:
    """Root info — useful as a browser-side health probe."""
    return {
        "service":   "PageIndex RAG API",
        "version":   "1.0.0",
        "docs":      "/docs",
        "health":    "/health",
        "lan_only":  not ALLOW_PUBLIC,
        "auth":      "X-API-Key required" if API_KEY else "open (LAN trust)",
        "endpoints": {
            "POST /start_session":               "create a new session",
            "POST /upload_pdf":                  "form: session_id, file (PDF)",
            "GET  /status/{session_id}":        "poll job status / ready_docs",
            "POST /query":                       "form: session_id, query",
            "POST /generate":                    "json: prompt (raw Ollama, no RAG)",
            "DELETE /end_session/{session_id}": "delete the session folder",
        },
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    n_sessions = sum(1 for d in SESSIONS_DIR.iterdir()
                     if d.is_dir() and (d / "metadata.json").is_file())
    with _jobs_mutex:
        n_running = len(_jobs_runtime)

    # Probe Ollama with a 1s timeout. "ok" is now true only if Ollama is up;
    # downstream /query and /generate would otherwise fail in surprising ways.
    # Offloaded to a thread so concurrent /health calls (load balancer
    # probes) don't queue behind one slow Ollama response.
    ollama_ok = False
    try:
        import requests as _req  # noqa: PLC0415
        r = await asyncio.to_thread(
            _req.get, f"{OLLAMA_HOST}/api/tags", timeout=1,
        )
        ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False

    # LiteParse availability — probe lazily, memoised by the wrapper.
    liteparse_info: dict[str, Any] = {"available": False, "path": None,
                                       "version": ""}
    try:
        from liteparse_engine import binary_version, is_available  # noqa: PLC0415
        from liteparse_engine.config import resolved_binary_path   # noqa: PLC0415
        liteparse_info["available"] = is_available()
        if liteparse_info["available"]:
            liteparse_info["path"]    = resolved_binary_path()
            liteparse_info["version"] = binary_version()
    except Exception:
        pass

    return {
        "ok":                  ollama_ok,
        "ollama_ok":           ollama_ok,
        "sessions":            n_sessions,
        "running_jobs":        n_running,
        "pipeline_queue_size": _queue_size(),
        "pipeline_workers":    MAX_CONCURRENT_PIPELINES,
        "ttl_seconds":         SESSION_TTL_SECONDS,
        "ollama_host":         OLLAMA_HOST,
        "lan_only":            not ALLOW_PUBLIC,
        "auth":                bool(API_KEY),
        "liteparse":           liteparse_info,
        "pipeline_defaults": {
            "use_liteparse":     API_USE_LITEPARSE,
            "use_region_router": API_USE_REGION_ROUTER,
            "use_block_index":   API_USE_BLOCK_INDEX,
            "block_index_chunk": API_BLOCK_INDEX_CHUNK,
        },
    }


@app.post("/start_session")
def start_session() -> dict[str, Any]:
    sid = uuid.uuid4().hex
    p = SESSIONS_DIR / sid
    (p / "pdfs").mkdir(parents=True, exist_ok=True)
    (p / "corpus").mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    _save_metadata(sid, {
        "session_id":    sid,
        "created_at":    now,
        "last_accessed": now,
        "uploads":       [],
        "jobs":          {},
        "ready_docs":    [],
    })
    log.info("session %s created", sid)
    return {
        "session_id":   sid,
        "created_at":   now,
        "ttl_seconds":  SESSION_TTL_SECONDS,
        "session_root": str((SESSIONS_DIR / sid).relative_to(ROOT_DIR)),
    }


@app.post("/upload_pdf")
async def upload_pdf(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    extract_images: bool = Form(False),
    enable_vision: bool = Form(False),
    use_liteparse:     bool | None = Form(None),
    use_region_router: bool | None = Form(None),
    use_block_index:   bool | None = Form(None),
    block_index_chunk: bool | None = Form(None),
) -> dict[str, Any]:
    """Save the PDF and start the pipeline asynchronously.

    Form fields (all optional except session_id + file):
        extract_images : opt-in PNG extraction of embedded images. Default
                         False because (a) pdf_parser used to run PaddleOCR
                         on every image (slowest CPU/RAM hog) and (b)
                         vision_engine renders whole pages for chart
                         analysis on its own, so the embedded PNGs are
                         unused for most QA queries.
        enable_vision  : run the vision pass (chart understanding).
                         Default FALSE because the vision model is the
                         slowest pipeline stage by a wide margin (5-15 s
                         per visual page on GPU, 30-180 s on CPU) and its
                         output is unused for text-only Q&A. Set True
                         only when the PDF has charts / donut graphs /
                         infographics whose data isn't in the surrounding
                         text — e.g. ``-F enable_vision=true``.
    """
    t_total = time.perf_counter()
    sess_path = _require_session(session_id)
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "file must be a .pdf")

    pdf_dir = sess_path / "pdfs"
    pdf_dir.mkdir(exist_ok=True)
    # Use only the basename — defeats absolute paths and dir-traversal in
    # the client-supplied filename. Then strip every non-safe char.
    raw_name  = os.path.basename(file.filename)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name).lstrip(".")
    if not safe_name.lower().endswith(".pdf") or safe_name == ".pdf":
        raise HTTPException(400, "filename must be a .pdf with a non-empty stem")
    if len(safe_name) > 120:
        stem, ext = safe_name[:-4], ".pdf"
        safe_name = stem[:116] + ext
    pdf_path = (pdf_dir / safe_name).resolve()
    if not str(pdf_path).startswith(str(pdf_dir.resolve())):
        raise HTTPException(400, "invalid filename")
    if pdf_path.exists():
        stem, ext = pdf_path.stem, pdf_path.suffix
        pdf_path = pdf_dir / f"{stem}_{uuid.uuid4().hex[:6]}{ext}"

    # ── Time the streamed upload separately ─────────────────────────────
    t_save = time.perf_counter()
    bytes_written = 0
    try:
        with pdf_path.open("wb") as f:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                bytes_written += len(chunk)
    finally:
        await file.close()
    save_seconds = time.perf_counter() - t_save

    if not pdf_path.exists() or pdf_path.stat().st_size < 1024:
        try:
            pdf_path.unlink()
        except Exception:
            pass
        raise HTTPException(400, "uploaded file is empty or too small")

    # ── Time the pipeline kickoff (Popen + metadata write) ──────────────
    t_spawn = time.perf_counter()
    doc_id     = _slugify(safe_name)
    corpus_dir = sess_path / "corpus"
    corpus_dir.mkdir(exist_ok=True)
    # _enqueue_pipeline writes BOTH the jobs entry AND the uploads entry
    # under the per-session lock in one save — no second write happens here
    # (which would have raced the worker's promotion to "running").
    job_id = _enqueue_pipeline(
        session_id, doc_id, pdf_path, corpus_dir,
        extract_images=extract_images,
        enable_vision=enable_vision,
        use_liteparse=use_liteparse,
        use_region_router=use_region_router,
        use_block_index=use_block_index,
        block_index_chunk=block_index_chunk,
        upload_entry={
            "doc_id":       doc_id,
            "pdf_filename": pdf_path.name,
            "size_bytes":   bytes_written,
            "save_seconds": round(save_seconds, 3),
        },
    )
    spawn_seconds = time.perf_counter() - t_spawn

    # Re-read the live status fresh from disk: the worker may have already
    # promoted this job from "queued" to "running" between enqueue and now.
    meta = _load_metadata(session_id)
    live_status = (meta.get("jobs", {}).get(job_id, {}) or {}).get("status", "queued")
    queue_pos   = _queue_position(job_id)

    total_seconds = time.perf_counter() - t_total
    log.info("upload_pdf doc=%s size=%.1fMB save=%s spawn=%s total=%s status=%s queue_pos=%d",
             doc_id, bytes_written / (1 << 20),
             _fmt_dur(save_seconds), _fmt_dur(spawn_seconds), _fmt_dur(total_seconds),
             live_status, queue_pos)

    return {
        "session_id":     session_id,
        "doc_id":         doc_id,
        "job_id":         job_id,
        "status":         live_status,            # "queued" or "running"
        "queue_position": queue_pos,              # 0 if already running
        "queue_size":     _queue_size(),
        "pdf_path":       str(pdf_path.relative_to(ROOT_DIR)),
        "log_path":       meta["jobs"][job_id]["log_path"],
        "size_bytes":     bytes_written,
        "size_mb":        round(bytes_written / (1 << 20), 2),
        "timing": {
            "save_seconds":  round(save_seconds, 3),
            "spawn_seconds": round(spawn_seconds, 3),
            "total_seconds": round(total_seconds, 3),
            "save_human":    _fmt_dur(save_seconds),
            "total_human":   _fmt_dur(total_seconds),
        },
    }


@app.get("/status/{session_id}")
def status(session_id: str) -> dict[str, Any]:
    _require_session(session_id)
    meta = _load_metadata(session_id)
    _touch_session(session_id)

    # For RUNNING jobs, compute live elapsed against the in-memory perf
    # clock so the caller sees how long they've been waiting. For
    # QUEUED jobs, surface their FIFO position. COMPLETED/FAILED jobs
    # already have duration_* persisted.
    jobs = meta.get("jobs", {}) or {}
    now = datetime.now(timezone.utc)
    for j_id, j in jobs.items():
        status = j.get("status")
        if status == "running":
            with _jobs_mutex:
                runtime = _jobs_runtime.get(j_id)
            if runtime and "started_perf" in runtime:
                elapsed = time.perf_counter() - runtime["started_perf"]
            else:
                try:
                    started = datetime.fromisoformat(j.get("started_at", ""))
                    elapsed = (now - started).total_seconds()
                except Exception:
                    elapsed = 0.0
            j["elapsed_seconds"] = round(elapsed, 1)
            j["elapsed_human"]   = _fmt_dur(elapsed)
        elif status == "queued":
            pos = _queue_position(j_id)
            j["queue_position"] = pos
            j["queue_size"]     = _queue_size()
            try:
                enq = datetime.fromisoformat(j.get("enqueued_at", ""))
                wait = (now - enq).total_seconds()
                j["queue_wait_seconds"] = round(wait, 1)
                j["queue_wait_human"]   = _fmt_dur(wait)
            except Exception:
                pass

    return {
        "session_id":    session_id,
        "created_at":    meta.get("created_at"),
        "last_accessed": meta.get("last_accessed"),
        "uploads":       meta.get("uploads", []),
        "jobs":          jobs,
        "ready_docs":    meta.get("ready_docs", []),
        "is_processing": _has_running_jobs(meta),
        "queue_size":    _queue_size(),
    }


@app.post("/query")
async def query(
    session_id: str = Form(...),
    query: str      = Form(...),
    top_docs: int   = Form(3),
    model: str      = Form(DEFAULT_TEXT_MODEL),
    timeout: int    = Form(180),
) -> dict[str, Any]:
    sess_path = _require_session(session_id)
    meta      = _load_metadata(session_id)
    ready     = meta.get("ready_docs", [])

    if not ready:
        if _has_running_jobs(meta):
            raise HTTPException(425, "no docs ready yet — pipeline is still running")
        raise HTTPException(409, "no PDFs uploaded for this session")
    if not query or not query.strip():
        raise HTTPException(400, "query must not be empty")

    # Clamp client-controlled limits to server-side maxima.
    top_docs = max(1, min(top_docs, 20))
    timeout  = max(5, min(timeout, 600))

    # Pre-flight Ollama. Without this, query.py runs, returns "Not found in
    # document." with confidence 0.0, and the client can't tell whether the
    # answer is genuinely absent or the LLM was unreachable.
    try:
        import requests as _req  # noqa: PLC0415
        r = _req.get(f"{OLLAMA_HOST}/api/tags", timeout=1)
        if r.status_code != 200:
            raise HTTPException(503, f"Ollama returned HTTP {r.status_code} at {OLLAMA_HOST}")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, f"Ollama not reachable at {OLLAMA_HOST}: {exc}")

    corpus_dir = sess_path / "corpus"
    cmd = [
        PYTHON_BIN, str(QUERY_PY),
        "--corpus-dir",  corpus_dir.as_posix(),
        "--query",       query,
        "--top-docs",    str(top_docs),
        "--model",       model,
        "--ollama-host", OLLAMA_HOST,
    ]
    t_query = time.perf_counter()
    try:
        proc = await asyncio.to_thread(
            subprocess.run, cmd,
            cwd=str(ROOT_DIR), capture_output=True, text=True, timeout=timeout,
            env=_CHILD_ENV,           # UTF-8 stdout — see _CHILD_ENV comment
        )
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t_query
        log.warning("query timed out after %s (limit=%ds) sid=%s",
                    _fmt_dur(elapsed), timeout, session_id)
        raise HTTPException(504, f"query timed out after {timeout}s")
    except Exception as exc:
        raise HTTPException(500, f"failed to run query.py: {exc}")
    query_seconds = time.perf_counter() - t_query

    _touch_session(session_id)
    if proc.returncode != 0:
        log.warning("query failed rc=%s elapsed=%s sid=%s",
                    proc.returncode, _fmt_dur(query_seconds), session_id)
        raise HTTPException(
            500,
            f"query.py exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout or '')[-2000:]}",
        )

    parsed = _parse_query_output(proc.stdout)
    parsed["session_id"]   = session_id
    parsed["model"]        = model
    parsed["docs_queried"] = ready[:top_docs]
    parsed["raw_stdout"]   = proc.stdout
    parsed["timing"] = {
        "query_seconds": round(query_seconds, 3),
        "query_human":   _fmt_dur(query_seconds),
        "model":         model,
        "top_docs":      top_docs,
    }
    log.info("query OK sid=%s model=%s docs=%d elapsed=%s conf=%.2f",
             session_id, model, top_docs, _fmt_dur(query_seconds),
             parsed.get("confidence", 0.0))
    return parsed


_RE_FINAL  = re.compile(r"Final Answer:\s*\n?(.*?)(?=\nSource:|\Z)", re.S)
_RE_SOURCE = re.compile(r"Source:\s*(.*?)(?=\nConfidence:|\Z)", re.S)
_RE_CONF   = re.compile(r"Confidence:\s*([0-9]*\.?[0-9]+)")


def _parse_query_output(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"answer": "", "source": "", "confidence": 0.0,
                           "parse_ok": False}
    if not text:
        return out
    found_any = False
    m = _RE_FINAL.search(text)
    if m:
        out["answer"] = m.group(1).strip()
        found_any = True
    m = _RE_SOURCE.search(text)
    if m:
        out["source"] = m.group(1).strip()
        found_any = True
    m = _RE_CONF.search(text)
    if m:
        try:
            out["confidence"] = float(m.group(1))
            found_any = True
        except ValueError:
            pass
    out["parse_ok"] = found_any
    return out


# ── /generate — raw Ollama pass-through (no RAG) ────────────────────────────
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: str  = Field(default_factory=lambda: DEFAULT_TEXT_MODEL)
    system: str = ""
    temperature: float = 0.2
    max_tokens: int = 512
    timeout: int = 180


@app.post("/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
    """Direct pass-through to Ollama's /api/chat (no session, no RAG).

    Useful for chat-style usage from a second device on the LAN that
    doesn't need PDF retrieval. RAG queries should hit /query instead.

    The HTTP call to Ollama runs in a worker thread so a 10-60 s LLM
    generation doesn't stall concurrent requests on the same event loop.
    """
    messages: list[dict[str, str]] = []
    if req.system.strip():
        messages.append({"role": "system", "content": req.system})
    messages.append({"role": "user", "content": req.prompt})
    payload = {
        "model":    req.model,
        "messages": messages,
        "stream":   False,
        "options":  {"temperature": req.temperature, "num_predict": req.max_tokens},
        "keep_alive": "30m",
    }
    t = time.perf_counter()
    try:
        r = await asyncio.to_thread(
            requests.post,
            f"{OLLAMA_HOST.rstrip('/')}/api/chat",
            json=payload, timeout=req.timeout,
        )
    except requests.exceptions.ConnectionError:
        raise HTTPException(502, f"cannot reach Ollama at {OLLAMA_HOST}")
    except requests.exceptions.Timeout:
        elapsed = time.perf_counter() - t
        log.warning("/generate Ollama timeout after %s (limit=%ds) model=%s",
                    _fmt_dur(elapsed), req.timeout, req.model)
        raise HTTPException(504, f"Ollama timed out after {req.timeout}s")
    elapsed = time.perf_counter() - t
    if r.status_code != 200:
        raise HTTPException(502, f"Ollama HTTP {r.status_code}: {r.text[:500]}")
    data = r.json()
    response_text = (data.get("message") or {}).get("content", "")
    log.info("/generate OK model=%s elapsed=%s out_chars=%d",
             req.model, _fmt_dur(elapsed), len(response_text))
    return {
        "model":    req.model,
        "response": response_text,
        "done":     bool(data.get("done", True)),
        "timing": {
            "generate_seconds": round(elapsed, 3),
            "generate_human":   _fmt_dur(elapsed),
        },
    }


@app.delete("/end_session/{session_id}")
async def end_session(session_id: str) -> dict[str, Any]:
    sess_path = _require_session(session_id)
    cancelled_queued = 0
    killed_running   = 0
    try:
        meta = _load_metadata(session_id)
        for j_id, j in (meta.get("jobs") or {}).items():
            status = j.get("status")
            if status == "queued":
                if _drop_from_queue(j_id):
                    cancelled_queued += 1
            elif status == "running":
                _kill_job(j_id)
                killed_running += 1
    except Exception:
        pass

    # Give the worker thread a brief moment to release the log file handle
    # and exit _run_one_pipeline before we wipe its working dir. Without
    # this, on Windows shutil.rmtree may collide with an in-flight write
    # to <session>/corpus/_jobs/<job_id>.log and leave half-deleted state.
    # asyncio.sleep yields the event loop so concurrent requests still
    # progress while we wait.
    if killed_running:
        deadline = time.perf_counter() + 3.0
        while time.perf_counter() < deadline:
            with _jobs_mutex:
                still_running = any(
                    _jobs_runtime.get(j_id) is not None
                    for j_id in (meta.get("jobs") or {}).keys()
                )
            if not still_running:
                break
            await asyncio.sleep(0.1)

    # MongoDB cleanup — when STORAGE_BACKEND=mongodb, the filesystem rmtree
    # alone leaves session docs orphaned in the collection. Best-effort:
    # cleanup failure must not block the filesystem half from running.
    # SESSION_KEEP_MONGO_ON_END=1 opts out (e.g. for audit-retained corpora).
    mongo_deleted = 0
    keep_mongo = os.environ.get("SESSION_KEEP_MONGO_ON_END", "").strip().lower() \
                 in ("1", "true", "yes", "on")
    if (os.environ.get("STORAGE_BACKEND", "").lower() in ("mongo", "mongodb")
            and not keep_mongo):
        try:
            from lib.mongo_storage import MongoStorage  # noqa: PLC0415
            store = MongoStorage()
            session_prefix = f"sessions/{session_id}/"
            mongo_deleted = await asyncio.to_thread(store.delete_prefix, session_prefix)
        except Exception as exc:
            log.warning("session %s: mongo cleanup failed: %s", session_id, exc)

    # In-memory cache invalidation BEFORE rmtree — page_loader's LRU
    # caches hold references to the JSON files we're about to delete;
    # clearing them now means a follow-up query against another session
    # never accidentally hits stale data. The cleanup module's calls
    # are all best-effort + no-raise.
    cleanup_report: dict[str, Any] = {}
    try:
        from lib.session_cleanup import clear_session_caches  # noqa: PLC0415
        cleanup_report = clear_session_caches(
            session_id=session_id,
            corpus_dir=sess_path / "corpus",
        ).to_dict()
    except Exception as exc:
        log.warning("session %s: in-memory cache cleanup raised: %s",
                    session_id, exc)

    await asyncio.to_thread(shutil.rmtree, sess_path, ignore_errors=True)
    with _locks_mutex:
        _session_locks.pop(session_id, None)
    log.info(
        "session %s deleted (cancelled_queued=%d killed_running=%d "
        "mongo_deleted=%d page_loader=%s hybrid_dropped=%d)",
        session_id, cancelled_queued, killed_running, mongo_deleted,
        cleanup_report.get("page_loader_cleared", False),
        cleanup_report.get("hybrid_entries_dropped", 0),
    )
    return {
        "deleted":           True,
        "session_id":        session_id,
        "cancelled_queued":  cancelled_queued,
        "killed_running":    killed_running,
        "mongo_deleted":     mongo_deleted,
        "mongo_kept":        keep_mongo,
        "cleanup":           cleanup_report,
    }


@app.post("/session/{session_id}/clear_cache")
async def clear_session_cache(session_id: str) -> dict[str, Any]:
    """Non-destructive cache flush for a live session.

    Useful when re-indexing a PDF in an existing session: drops the
    in-memory LRU caches that may hold references to about-to-be-
    overwritten JSON files, without deleting the session itself.

    Touches the same caches as ``/end_session`` (page_loader,
    hybrid_retrieval, future block_index / region_router registries)
    but leaves the on-disk session corpus + MongoDB docs untouched.
    """
    sess_path = _require_session(session_id)
    _touch_session(session_id)
    try:
        from lib.session_cleanup import clear_session_caches  # noqa: PLC0415
        report = clear_session_caches(
            session_id=session_id,
            corpus_dir=sess_path / "corpus",
        ).to_dict()
    except Exception as exc:
        raise HTTPException(
            500, f"cache cleanup raised: {exc}",
        )
    log.info("session %s cache cleared "
             "(page_loader=%s hybrid_dropped=%d)",
             session_id,
             report.get("page_loader_cleared", False),
             report.get("hybrid_entries_dropped", 0))
    return {
        "session_id": session_id,
        "cleared":    True,
        "cleanup":    report,
    }


# ── Startup banner ──────────────────────────────────────────────────────────
def print_banner(host: str, port: int, lan_ip: str, fw_ok: bool, fw_msg: str) -> None:
    bar = "=" * 64
    if API_KEY:
        auth_line = "Auth      : X-API-Key header required"
    elif ALLOW_PUBLIC:
        auth_line = "Auth      : OPEN TO ANY HOST (ALLOW_PUBLIC=1, no API_KEY)"
    else:
        auth_line = "Auth      : open within LAN (private IPs only)"
    lines = [
        bar,
        "  PageIndex RAG API ready",
        bar,
        f"  Local URL : http://localhost:{port}",
        f"  LAN URL   : http://{lan_ip}:{port}",
        f"  Bind addr : http://{host}:{port}  (do NOT open in a browser)",
        f"  Docs UI   : http://{lan_ip}:{port}/docs",
        f"  Health    : http://{lan_ip}:{port}/health",
        f"  {auth_line}",
        f"  Ollama    : {OLLAMA_HOST}",
        f"  Sessions  : {SESSIONS_DIR}  (TTL={SESSION_TTL_SECONDS}s)",
        f"  Workers   : {MAX_CONCURRENT_PIPELINES} pipeline (queue serialises uploads)",
        f"  Pipeline  : liteparse={('on' if API_USE_LITEPARSE else 'off')}"
        f" region_router={('on' if API_USE_REGION_ROUTER else 'off')}"
        f" block_index={('on' if API_USE_BLOCK_INDEX else 'off')}"
        f" chunks={('on' if API_BLOCK_INDEX_CHUNK else 'off')}",
        f"  Firewall  : {'OK - ' if fw_ok else 'MANUAL - '}{fw_msg}",
        bar,
        "  Test from THIS machine:",
        f"    curl http://localhost:{port}/health",
        "  Test from another LAN device:",
        f"    curl http://{lan_ip}:{port}/health",
        bar,
    ]
    print("\n".join(lines), flush=True)


# ── Entrypoint ──────────────────────────────────────────────────────────────
def main() -> None:
    import uvicorn

    requested_port = API_PORT
    chosen_port = requested_port if is_port_free(requested_port, API_HOST) \
        else find_open_port(requested_port + 1, API_HOST)
    if chosen_port != requested_port:
        log.warning("port %d in use - falling back to %d",
                    requested_port, chosen_port)

    fw_ok, fw_msg = configure_firewall(chosen_port)
    if fw_ok:
        log.info("firewall: %s", fw_msg)
    else:
        log.warning("firewall: %s", fw_msg)

    lan_ip = get_lan_ip()
    print_banner(API_HOST, chosen_port, lan_ip, fw_ok, fw_msg)

    uvicorn.run(
        "api_server:app",
        host=API_HOST,
        port=chosen_port,
        reload=False,
        workers=1,
        log_level="warning",   # we have our own access log middleware
    )


if __name__ == "__main__":
    main()
