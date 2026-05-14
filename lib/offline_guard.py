"""
Offline guard — enforce fully-local operation across the pipeline.

The project's hard requirement is that every LLM call and every model
load runs against local resources only. Ollama at
``localhost:11434`` is the only allowed network endpoint at inference
time. Model weights for HuggingFace, transformers, PaddleOCR, Marker,
Docling, MinerU, DocLayout-YOLO, BGE-M3, and CLIP are pre-cached on
disk and never re-fetched.

Most of these libraries default to "check the internet on every load"
unless told otherwise. We tell them otherwise by setting environment
variables BEFORE the libraries are imported.

``pageindex_core/utils.py`` already sets these vars on its own import,
but it's not the only entry point any more. This module centralises
the same guards plus a few extras (datasets, tokenizers, docling,
huggingface_hub timeout) so any new code path can call
``activate_offline_mode()`` once at startup and be confident no
library will phone home.

Usage
─────
At the very top of every entry point (run_pipeline.py, query.py,
region_router/__init__.py)::

    from lib.offline_guard import activate_offline_mode
    activate_offline_mode()

That's it. Idempotent. Safe to call from any thread.

Audit
─────
``offline_audit()`` returns the current state — which env vars are
set, whether the embedding model cache is populated, whether Ollama
is reachable. ``doctor.py`` calls this; ``--offline-audit`` on any
CLI surfaces the same info.
"""

from __future__ import annotations

import os
from typing import Any

# ── Env vars we own ──────────────────────────────────────────────────────────
# Every line below has been verified to actually gate a network call somewhere
# in the dep tree. Don't add aspirational entries — when a library exposes a
# real "offline" knob, list it here and link to the source line that reads it.
_OFFLINE_ENV: dict[str, str] = {
    # HuggingFace hub: skip the "is there a newer revision?" probe and refuse
    # to download anything that isn't already cached locally.
    "HF_HUB_OFFLINE":            "1",
    # transformers: skip its own model-card lookup on from_pretrained().
    "TRANSFORMERS_OFFLINE":      "1",
    # datasets (if anyone uses it for evals) — same offline semantics.
    "HF_DATASETS_OFFLINE":       "1",
    # tokenizers: avoid threadpool spawn that occasionally races a download.
    "TOKENIZERS_PARALLELISM":    "false",
    # huggingface_hub fast-fail: if a cached file is missing, raise instead of
    # blocking on a network request. Newer hub versions honour this.
    "HF_HUB_DOWNLOAD_TIMEOUT":   "5",
    # litellm: kill the call-home telemetry that the first completion fires.
    "DISABLE_TELEMETRY":         "True",
    "LITELLM_DISABLE_TELEMETRY": "True",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    # docling: skip the model-update check on convert().
    "DOCLING_OFFLINE":           "1",
    # paddleocr writes to ~/.paddleocr; this var lets users redirect when
    # the home dir isn't writable in air-gapped sandboxes.
    # (We don't FORCE a value — only set if the user already chose one.)
    # PADDLE_OCR_BASE_DIR: not defaulted.
}

# ── Cloud SDKs deliberately disarmed ─────────────────────────────────────────
# marker-pdf, magic-pdf, and litellm all transitively install openai,
# anthropic, google-genai, and boto3. They are NEVER invoked in this
# pipeline's default code paths — but a missed flag (``marker --use-llm``,
# a stray ``litellm.completion("gpt-...")``, a leftover AWS profile)
# could fire a real outbound call. We pre-emptively neutralise every
# cloud SDK so that even if a code path tried, the SDK fails fast with
# an auth error instead of phoning home.
#
# Two layers of defence:
#   1. API keys set to an obviously-invalid sentinel. The SDK does not
#      send a request if the key is empty; if it does, the request fails
#      with 401 immediately.
#   2. Base URLs pointed at a deliberate dead loopback port (127.0.0.1:1).
#      Even if a key is somehow re-supplied, the TCP connect refuses
#      instantly and the call never leaves the box.
#
# We use ``os.environ[key] = value`` (NOT setdefault) for the sentinels —
# we deliberately want to override real keys that might be sitting in
# ``~/.openai``, ``~/.aws/credentials``, or a parent shell. Operators who
# DELIBERATELY need cloud access for an unrelated tool can unset
# PAGEINDEX_OFFLINE_DISARM_CLOUD before invoking the entry point.
_DEAD_LOCAL = "http://127.0.0.1:1/"
_CLOUD_DISARM: dict[str, str] = {
    # OpenAI SDK
    "OPENAI_API_KEY":                  "OFFLINE-DISARMED",
    "OPENAI_BASE_URL":                 _DEAD_LOCAL,
    "OPENAI_ORG_ID":                   "",
    # Anthropic SDK
    "ANTHROPIC_API_KEY":               "OFFLINE-DISARMED",
    "ANTHROPIC_BASE_URL":              _DEAD_LOCAL,
    # Google Gen AI / Gemini SDK
    "GOOGLE_API_KEY":                  "OFFLINE-DISARMED",
    "GEMINI_API_KEY":                  "OFFLINE-DISARMED",
    "GOOGLE_APPLICATION_CREDENTIALS":  "",
    # AWS (boto3 / botocore — pulled in by magic-pdf)
    "AWS_ACCESS_KEY_ID":               "OFFLINE-DISARMED",
    "AWS_SECRET_ACCESS_KEY":           "OFFLINE-DISARMED",
    "AWS_SESSION_TOKEN":               "",
    "AWS_PROFILE":                     "",
    "AWS_EC2_METADATA_DISABLED":       "true",   # block IMDS lookup
    # Azure OpenAI (sometimes used as a litellm provider)
    "AZURE_OPENAI_API_KEY":            "OFFLINE-DISARMED",
    "AZURE_OPENAI_ENDPOINT":           _DEAD_LOCAL,
    # Cohere, Mistral cloud, Groq, Together — listed for completeness.
    "COHERE_API_KEY":                  "OFFLINE-DISARMED",
    "MISTRAL_API_KEY":                 "OFFLINE-DISARMED",
    "GROQ_API_KEY":                    "OFFLINE-DISARMED",
    "TOGETHER_API_KEY":                "OFFLINE-DISARMED",
    # Marker-pdf has its own toggle for LLM-augmented mode. Force it off.
    "MARKER_USE_LLM":                  "false",
}

# Operator escape hatch — when they DELIBERATELY want cloud SDKs working
# (e.g. running a non-PageIndex tool from the same env), set this to "1".
_DISARM_OPT_OUT = "PAGEINDEX_OFFLINE_DISARM_CLOUD"

# Env var the user sets explicitly to opt OUT of inference-time downloads.
# When STRICT, new providers fail fast at construction if their weights
# aren't already cached, instead of blocking on a hung download.
_STRICT_VAR = "PAGEINDEX_OFFLINE_STRICT"


def activate_offline_mode() -> None:
    """Set every offline env var; idempotent.

    Two-phase application:

    1. ``_OFFLINE_ENV`` is applied with ``setdefault`` — an operator who
       deliberately set a different value via the shell wins. That
       matters when someone temporarily flips ``HF_HUB_OFFLINE=0`` to
       download a new model.

    2. ``_CLOUD_DISARM`` is applied with HARD overwrite — we WANT to
       trample stale API keys / AWS profiles that might be sitting in
       the parent shell or ``~/.aws/credentials``. Set
       ``PAGEINDEX_OFFLINE_DISARM_CLOUD=0`` to opt out (e.g. when the
       same venv is also used to run an unrelated tool that legitimately
       needs cloud creds).
    """
    for key, val in _OFFLINE_ENV.items():
        os.environ.setdefault(key, val)

    disarm = os.environ.get(_DISARM_OPT_OUT, "1").strip().lower()
    if disarm not in ("0", "false", "no", "off"):
        for key, val in _CLOUD_DISARM.items():
            os.environ[key] = val


def is_strict_offline() -> bool:
    """True when the operator opted into PAGEINDEX_OFFLINE_STRICT=1.

    Strict mode is observed by the optional providers in
    ``region_router/providers.py``: when set, they refuse to attempt a
    first-time weight download and raise a clear error instead. This
    is useful in air-gapped deployments where a silent network attempt
    would hang for the full timeout.
    """
    return os.environ.get(_STRICT_VAR, "").strip().lower() in ("1", "true", "yes", "on")


# ── Audit ────────────────────────────────────────────────────────────────────

def offline_audit() -> dict[str, Any]:
    """Return a structured snapshot of offline-mode state for diagnostics.

    Shape::
        {
          "env": {var: value | None, ...},          # each managed env var
          "strict_offline": bool,                    # PAGEINDEX_OFFLINE_STRICT
          "ollama":  {"reachable": bool, "host": "http://localhost:11434"},
          "model_caches": {
              "huggingface": {"path": str, "exists": bool, "size_mb": int},
              "paddleocr":   {"path": str, "exists": bool},
              "ultralytics": {"path": str, "exists": bool},
          },
        }

    Safe to call without an active network connection.
    """
    return {
        "env":             _env_snapshot(),
        "strict_offline":  is_strict_offline(),
        "ollama":          _ollama_reachable(),
        "model_caches":    _model_cache_status(),
        "cloud_disarm":    _cloud_disarm_status(),
        "cloud_sdks":      _cloud_sdks_installed(),
    }


def offline_audit_lines() -> list[str]:
    """Human-readable audit, one item per line. Used by doctor.py.

    Uses ASCII-only markers ([OK] / [--]) so the output is safe on
    Windows cp1252 consoles — the rest of the project does the same.
    """
    a = offline_audit()
    out: list[str] = []
    out.append("Offline mode env vars:")
    for k, v in a["env"].items():
        flag = "[OK]" if v else "[--]"
        out.append(f"  {flag} {k} = {v or '<not set>'}")
    out.append(f"Strict offline (PAGEINDEX_OFFLINE_STRICT): "
                f"{'ON' if a['strict_offline'] else 'off'}")
    o = a["ollama"]
    out.append(f"Ollama reachable at {o['host']}: "
                f"{'YES' if o['reachable'] else 'NO'}")
    out.append("Model caches:")
    for name, info in a["model_caches"].items():
        if info["exists"]:
            extra = f" ({info.get('size_mb', '?')} MB)" if info.get("size_mb") else ""
            out.append(f"  [OK] {name}: {info['path']}{extra}")
        else:
            out.append(f"  [--] {name}: missing -- would need first-install internet")
    out.append("Cloud SDKs installed in venv (informational):")
    sdks = a["cloud_sdks"]
    if not any(sdks.values()):
        out.append("  [OK] none -- no cloud SDK present in the environment")
    else:
        for name, present in sdks.items():
            flag = "[!]" if present else "[OK]"
            note = "installed (disarmed)" if present else "absent"
            out.append(f"  {flag}  {name:<14s}  {note}")
    out.append("Cloud-SDK disarm state:")
    cd = a["cloud_disarm"]
    out.append(f"  Disarm active: {'YES' if cd['active'] else 'NO -- opt-out env var set'}")
    out.append(f"  Sentinel keys set: {cd['sentinel_keys_set']}/{cd['sentinel_keys_total']}")
    return out


# ── Internal helpers ─────────────────────────────────────────────────────────

def _env_snapshot() -> dict[str, str | None]:
    return {k: os.environ.get(k) for k in _OFFLINE_ENV}


def _ollama_reachable(timeout: float = 1.5) -> dict[str, Any]:
    host = os.environ.get("OLLAMA_API_BASE", "http://127.0.0.1:11434")
    try:
        import requests  # noqa: PLC0415
        r = requests.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        return {"reachable": r.ok, "host": host,
                "status_code": r.status_code if r.ok else None}
    except Exception as exc:
        return {"reachable": False, "host": host, "error": str(exc)}


def _model_cache_status() -> dict[str, dict[str, Any]]:
    home = os.path.expanduser("~")
    candidates = {
        "huggingface": os.path.join(home, ".cache", "huggingface"),
        "paddleocr":   os.path.join(home, ".paddleocr"),
        "ultralytics": os.path.join(home, ".cache", "ultralytics"),
    }
    out: dict[str, dict[str, Any]] = {}
    for name, path in candidates.items():
        info: dict[str, Any] = {"path": path, "exists": os.path.isdir(path)}
        if info["exists"]:
            try:
                info["size_mb"] = _dir_size_mb(path)
            except Exception:
                pass
        out[name] = info
    return out


def _dir_size_mb(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                continue
    return total // (1024 * 1024)


def _cloud_disarm_status() -> dict[str, Any]:
    """Report how many of the cloud-SDK sentinels are currently in env.

    Used by the audit to confirm activate_offline_mode actually applied
    the disarm. ``active`` follows the opt-out env var; ``sentinel_keys_set``
    counts how many of ``_CLOUD_DISARM`` keys carry the sentinel value
    (an operator passing a real key would show as set but NOT sentinel).
    """
    opt_out = os.environ.get(_DISARM_OPT_OUT, "1").strip().lower()
    active = opt_out not in ("0", "false", "no", "off")
    sentinel_set = sum(
        1 for k, v in _CLOUD_DISARM.items()
        if os.environ.get(k, "") == v
    )
    return {
        "active":              active,
        "sentinel_keys_set":   sentinel_set,
        "sentinel_keys_total": len(_CLOUD_DISARM),
    }


def _cloud_sdks_installed() -> dict[str, bool]:
    """Report which cloud-LLM/storage SDKs are importable in the venv.

    Informational — these are PRESENT because marker-pdf and magic-pdf
    transitively install them. ``activate_offline_mode`` disarms each
    one via the env-var sentinels in ``_CLOUD_DISARM``.
    """
    import importlib.util
    sdks = {
        "openai":         False,
        "anthropic":      False,
        "google.genai":   False,
        "boto3":          False,
        "azure-openai":   False,
        "cohere":         False,
        "mistralai":      False,
        "groq":           False,
        "together":       False,
    }
    name_map = {
        "openai":       "openai",
        "anthropic":    "anthropic",
        "google.genai": "google.genai",
        "boto3":        "boto3",
        "azure-openai": "openai",   # azure-openai re-uses the openai SDK
        "cohere":       "cohere",
        "mistralai":    "mistralai",
        "groq":         "groq",
        "together":     "together",
    }
    for label, mod in name_map.items():
        try:
            sdks[label] = importlib.util.find_spec(mod) is not None
        except (ValueError, ModuleNotFoundError):
            sdks[label] = False
    return sdks


__all__ = [
    "activate_offline_mode",
    "is_strict_offline",
    "offline_audit",
    "offline_audit_lines",
]
