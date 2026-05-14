"""
Central configuration for the Vision Understanding Engine (Step 8).
All tunable parameters live here — change once, affects the entire pipeline.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
VISION_OUTPUT_DIR = os.path.join("vision_engine", "output")
VISION_JSON_DIR   = os.path.join(VISION_OUTPUT_DIR, "json")
VISION_IMAGE_DIR  = os.path.join(VISION_OUTPUT_DIR, "images")

# ── Ollama ─────────────────────────────────────────────────────────────────────
OLLAMA_HOST    = "http://localhost:11434"
OLLAMA_MODEL   = "qwen2.5vl:7b"   # PRIMARY vision model. ~13 GB on disk +
                                  # vision encoder + KV cache. Designed for
                                  # the 16 GB GPU tier (RTX 5070 Ti Super);
                                  # heavier than 3B but produces materially
                                  # sharper structured-categories coverage
                                  # on dashboards / infographics / mixed
                                  # layouts (~13/15 vs ~10/15 for 3B).
                                  # IMPORTANT: vision models are used here
                                  # ONLY for charts / diagrams / figures —
                                  # NEVER as the primary OCR engine
                                  # (PaddleOCR handles OCR). Override:
                                  #   --vision-model qwen2.5vl:3b
                                  #     (faster but less coverage; useful
                                  #      on 12 GB GPUs or for chart-light
                                  #      corpora — see "qwen2.5vl:3b" in
                                  #      VISION_MODELS below)
                                  #   --vision-model moondream
                                  #     (~3 s/page fast path; weaker
                                  #      structured JSON — use only when
                                  #      raw captions are enough)
                                  # The vision page-count is already
                                  # tightened by the page_classifier
                                  # `mixed`-image-area gate, so per-page
                                  # cost matters more than total pages.
OLLAMA_TIMEOUT = 180              # seconds per image — qwen2.5vl:7b runs
                                  # ~9-15 s/page on a 16 GB GPU after warmup;
                                  # 180s leaves headroom for cold load.
                                  # First-page-after-load can hit 45-60 s.

# Keep the model resident between vision calls so we don't pay the load tax
# every 5 minutes (Ollama's default). Set to "1h" if your indexing run is
# longer or "0" to unload immediately after each call.
OLLAMA_KEEP_ALIVE = "30m"

# Cap on response tokens. Dashboard pages run ~1500-1800 tokens of structured
# JSON; table-heavy pages with multiple sub-tables (e.g. BRSR employee
# breakdowns) can push 3000+ tokens because every row becomes its own item.
# 4096 covers both safely with headroom; raise to 6144 only if a specific
# page truncates (visible as "Could not parse JSON" warnings in stderr).
OLLAMA_NUM_PREDICT = 4096

# Models known to support vision (multimodal) in Ollama.
# Order reflects the project default plus speed/quality trade-offs:
#   qwen2.5vl:7b — PRIMARY (sharper structured JSON on the 16 GB GPU tier)
#   qwen2.5vl:3b — faster, less coverage (still useful for chart-light corpora)
#   moondream    — fastest (~3 s/page) but produces empty categories on
#                  dashboard / infographic pages — chart-only docs only
#
# NOT RECOMMENDED for this pipeline (per architecture spec):
#   - Any 32B+ VLM. Slower than the gains buy.
#   - Vision models AS A PRIMARY OCR ENGINE. PaddleOCR (with SuryaOCR as
#     fallback) is the OCR path; vision is reserved for charts / diagrams.
VISION_MODELS: list[str] = [
    "qwen2.5vl:7b",
    "qwen2.5vl",
    "qwen2.5vl:3b",
    "moondream",
    "minicpm-v",
    "bakllava",
    "llava",
    "llava:7b",
    "llava:13b",
    "llama3.2-vision",
    "llama3.2-vision:11b",
    "qwen2-vl",
    "phi3",
]

# ── Image Preprocessing ────────────────────────────────────────────────────────
# Maximum pixel dimension (width or height) before sending to vision model.
# Smaller = faster inference / lower VRAM. 1024 is a good balance.
MAX_IMAGE_DIM = 1024

# Images smaller than this in BOTH dimensions are skipped (logos, artifacts).
MIN_ANALYSIS_DIM = 60

# ── OCR ────────────────────────────────────────────────────────────────────────
OCR_LANGUAGE      = "en"
OCR_USE_ANGLE_CLS = True
# Set False to force CPU even when paddlepaddle-gpu is installed.
# True = use GPU when available; PaddleOCR auto-detects via paddlepaddle-gpu
# but some 2.x builds need an explicit ``use_gpu`` kwarg, so we pass it.
# Requires: pip install paddlepaddle-gpu (replacing paddlepaddle).
OCR_USE_GPU       = False  # Python 3.13 has no paddlepaddle-gpu wheel yet;
                            # OCR runs CPU-only. Switch to True after migrating
                            # to a Python 3.12 venv with paddlepaddle-gpu.

# ── Visual Type Detection Thresholds ──────────────────────────────────────────
# Maximum pixel dimension to classify as a logo.
LOGO_MAX_DIM = 200
# Aspect ratio (width/height) threshold for signature strip detection.
SIGNATURE_MIN_ASPECT = 4.0
# Minimum OCR text length to consider an image text-heavy (table_image/infographic).
TEXT_HEAVY_MIN_CHARS = 80

# ── Confidence by Analysis Method ─────────────────────────────────────────────
METHOD_CONFIDENCE: dict[str, float] = {
    "ollama_vision": 0.90,
    "ocr_only":      0.55,
    "rule_based":    0.30,
}

# ── Analysis Limits ────────────────────────────────────────────────────────────
MAX_INSIGHTS   = 5    # maximum insights in output
MAX_KEY_VALUES = 10   # maximum key_values in output
OCR_CONTEXT_CHARS = 400  # max characters of OCR text sent as context to LLM
