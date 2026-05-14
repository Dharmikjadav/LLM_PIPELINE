"""
Central configuration for the Final QA Engine (Steps 9 + 10).
All tunable parameters live here — change once, affects the entire pipeline.
"""

# ── Ollama ─────────────────────────────────────────────────────────────────────
OLLAMA_HOST    = "http://localhost:11434"
OLLAMA_MODEL   = "qwen2.5:14b"   # PRIMARY QA model. ~9 GB on disk, ~10–12 GB
                                 # VRAM at runtime. Fits a 16 GB GPU
                                 # (e.g. RTX 5070 Ti Super) with headroom
                                 # for the vision encoder side-by-side.
                                 # Strong numeric extraction + multi-step
                                 # reasoning vs the 8B class. Override:
                                 #   --model qwen3:8b      (faster, less VRAM)
                                 #   --model gemma3:12b    (alternate)
                                 #   --model mistral-small (alternate)
                                 #   --model qwen2.5:3b    (8 GB cards / CPU)
                                 # Budget auto-shrinks for smaller models
                                 # via context_budget_for() below.
OLLAMA_TIMEOUT = 120             # seconds per request — qwen2.5:14b on GPU
                                 # streams in 8-45s; 120s leaves headroom for
                                 # cold load on first call. Bump to 360 if
                                 # you fall back to CPU.

# Models known to work well for document QA (text-only, not vision).
SUPPORTED_MODELS: list[str] = [
    # ── Primary (qwen2.5:14b is the project default; 16 GB GPU tier) ─────────
    "qwen2.5:14b",
    "qwen2.5",
    # ── Recommended alternates (12-14 GB tier) ───────────────────────────────
    "gemma3:12b",
    "gemma3",
    "mistral-small",
    "mistral-small:24b",
    # ── 8B class (faster, 8-10 GB VRAM) ─────────────────────────────────────
    "qwen3:8b",
    "llama3.1:8b",
    "llama3.1",
    # ── Lightweight (CPU / 8 GB GPU) ────────────────────────────────────────
    "qwen2.5:3b",
    "llama3.2:3b",
    "llama3.2",
    "phi3",
    "phi3.5",
    "mistral",
    "mistral:7b",
    "gemma",
    "gemma:7b",
    "gemma2",
    "deepseek-r1:7b",
]

# ── LLM Generation ────────────────────────────────────────────────────────────
TEMPERATURE = 0.2    # deterministic — prevents hallucination
STREAMING   = True   # yield answer tokens in real-time

# Hard cap on answer-generation output length. Phase 3.4 dropped this from
# 3000→1500 because (a) most answers fit comfortably in 1500 tokens —
# 3000 mostly burned tokens on retries that copied the evidence verbatim,
# and (b) with the new 4500-token evidence budget below, 4500 + ~1000 prompt
# + 1500 answer = 7000 fits qwen3:8b's 8K window with headroom. Override
# per-call via num_predict in extra options.
MAX_ANSWER_TOKENS = 1500

# ── Context Budget ────────────────────────────────────────────────────────────
# Total character budget for the evidence block (legacy — used as a fallback
# when token estimation isn't available). Conservative for 3B models;
# increase to 5000–8000 for 7B+.
MAX_CONTEXT_CHARS = 3000

# Token budget for the evidence block. Used by ``ContextAssembler`` via
# ``lib.token_estimate.estimate_tokens`` so dense numeric tables (which
# tokenize at ~2.3 chars/token) don't silently overflow the model's window.
#
# Budget is *model-aware* via ``context_budget_for(model_name)``:
#   - 3B-or-smaller models:  1800 tokens (4K context window)
#   - 7B-or-larger models:   4000 tokens (8K context window)
# 4000 evidence + ~1000 prompt + ~1000 answer fits qwen3.5:9b's 8K window.
MAX_CONTEXT_TOKENS = 4500        # for 7B+ models. Phase 3.4 dropped 8000→4500
                                 # to force the assembler + top-k caps to
                                 # surface the most relevant evidence rather
                                 # than admitting everything that fits.
                                 # 4500 + ~1000 prompt + 1500 answer = 7000
                                 # fits qwen3:8b's 8K window with headroom.
MAX_CONTEXT_TOKENS_SMALL = 2500  # Phase 3.4: 3500→2500 for 3B-or-smaller
                                 # models. Combined with the tightened
                                 # MAX_PAGES_IN_CONTEXT=4 and per-type top-k
                                 # caps of 2 tables / 2 charts, the smaller
                                 # budget concentrates evidence rather than
                                 # spreading across borderline-relevant pages.

# Fraction of budget allocated per evidence type.
TABLE_BUDGET_FRACTION = 0.50   # tables are highest priority (was 0.60)
TEXT_BUDGET_FRACTION  = 0.25   # page text + node summaries (was 0.30)
IMAGE_BUDGET_FRACTION = 0.25   # chart/image summaries (was 0.10 — increased for charts)

# ── Table Limits ──────────────────────────────────────────────────────────────
MAX_TABLE_ROWS       = 40   # truncate large tables
# Top-k cap: max tables included in one prompt. Tightened 8→2 (Phase 3 of the
# 2026 optimization pass) — the LLM consistently confused which table the
# answer came from when 4+ were sent. The retry path (engine._maybe_retry_…)
# can temporarily widen this when NOT_FOUND fires after a confident retrieval.
MAX_TABLES_IN_CONTEXT = 2

# ── Text Limits ───────────────────────────────────────────────────────────────
# Per-page char cap. Bumped 2000→3500: dense paragraph queries (policy
# descriptions, MD&A discussions, board reports) routinely produced bodies
# of 2500-3500 chars where the actual answer sentence sat in the second
# half of the paragraph. The token budget in ContextAssembler.build is
# still the real total cap, so a richer page just consumes more of the
# budget at the cost of later, lower-priority pages — exactly what we want
# for explanation queries where one good page beats five mediocre ones.
MAX_TEXT_CHARS_PER_PAGE = 3500
# Max pages contributing text. Tightened 12→4 (Phase 3 of the 2026
# optimization pass) — concentrating evidence on the top 4 most relevant
# pages reduced "wrong page retrieved" errors. The retry-on-not-found path
# uses a multiplier to temporarily lift this cap when a confident retrieval
# returns NOT_FOUND.
MAX_PAGES_IN_CONTEXT    = 4

# ── Image Limits ──────────────────────────────────────────────────────────────
# Top-k cap: max image/chart summaries included. Tightened 8→2 (Phase 3 of
# the 2026 optimization pass) — vision summaries are the noisiest evidence
# type; capping at 2 forces ranking to surface the actually relevant chart.
MAX_IMAGE_SUMMARIES = 2

# ── Answer Behaviour ──────────────────────────────────────────────────────────
# Exact phrase the LLM should use (and the engine checks for) when no answer found.
NOT_FOUND_PHRASE = "Not found in document."

# Minimum retrieval confidence to attempt LLM answering.
MIN_RETRIEVAL_CONFIDENCE = 0.05

# ── Confidence-aware retry ────────────────────────────────────────────────────
# When retrieval was confident but the LLM returns "Not found", retry once
# with a larger evidence budget — most of these failures are budget-truncation.
RETRY_ON_NOT_FOUND_CONF_THRESHOLD = 0.65  # min retrieval confidence to retry
                                         # (raised from 0.50 — at 0.50 the
                                         # retry fired on borderline cases
                                         # that were genuinely "not found",
                                         # doubling QA latency for nothing.
                                         # Phase B/B4 further gates this
                                         # on actual evidence truncation.)
RETRY_BUDGET_MULTIPLIER            = 1.5   # multiply context budget for retry
RETRY_TOP_K_MULTIPLIER             = 2.0   # multiply per-type top-k caps on
                                          # retry (Phase 3.3) — recovers the
                                          # third/fourth best table/chart that
                                          # the tightened defaults would drop


def context_budget_for(model_name: str | None) -> int:
    """Pick a token budget that fits the named Ollama model.

    3B-or-smaller models have ~4K-token windows: 2500 tokens of evidence
    leaves room for prompt + answer. Larger models (7B+) have 8K windows
    and use 4500 tokens.

    The ``MAX_CONTEXT_TOKENS`` environment variable overrides both, used by
    ``query.py --max-context-tokens`` so the user can tighten or relax the
    cap without editing config.

    Unknown / empty names default to the larger budget — most users hitting
    this path are on qwen3:8b.
    """
    import os  # noqa: PLC0415 — kept inside function so the env override is
    # picked up at call time, not at import time.
    env_override = os.environ.get("MAX_CONTEXT_TOKENS")
    if env_override:
        try:
            return max(500, int(env_override))
        except ValueError:
            pass
    if not model_name:
        return MAX_CONTEXT_TOKENS
    name = model_name.lower()
    # Heuristic: treat anything containing ":3b", ":1b", "phi3" (3.8B but
    # narrow context), or "tinyllama" as small.
    small_markers = (":3b", ":1b", ":1.5b", ":0.5b", "phi3", "phi-3",
                     "tinyllama", "gemma:2b")
    if any(m in name for m in small_markers):
        return MAX_CONTEXT_TOKENS_SMALL
    return MAX_CONTEXT_TOKENS
