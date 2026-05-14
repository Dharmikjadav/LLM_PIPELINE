"""
Robust JSON extraction for LLM responses.

Local models (llava, llama3.2:3b, qwen2.5:3b, moondream) frequently emit
JSON that is *almost* valid but trips ``json.loads``. This module collapses
all the malformations we see in practice into a single ``extract_json``
function that returns ``dict | list | None``.

Used by both ``pageindex_core/utils.py`` (TOC building) and
``vision_engine/processors/result_parser.py`` (chart extraction).

Three attempts, each progressively more aggressive:
  1. Fast path — strip markdown fences and try ``json.loads`` directly
  2. Aggressive repair — bracket isolation, smart-quote / Python-literal
     replacement, trailing-comma removal, missing-comma insertion
  3. ``json5`` fallback (if installed) — handles further malformations
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any


__all__ = ["extract_json"]


def _find_balanced_json(text: str) -> str | None:
    """Return the first balanced ``{...}`` or ``[...]`` substring in ``text``.

    Picks whichever outer bracket appears first — otherwise an array of
    objects (``[{...},{...}]``) would match the inner ``{...}`` and lose
    the wrapping array.
    """
    if not text:
        return None
    candidates: list[tuple[int, str, str]] = []
    for open_c, close_c in (("{", "}"), ("[", "]")):
        idx = text.find(open_c)
        if idx >= 0:
            candidates.append((idx, open_c, close_c))
    if not candidates:
        return None
    candidates.sort()  # earliest bracket wins
    for start, open_c, close_c in candidates:
        depth = 0
        in_str = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == open_c:
                depth += 1
            elif ch == close_c:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def _repair_json(text: str) -> str:
    """Apply progressively more aggressive repairs to make ``text`` parseable."""
    # Pull out of markdown fences if present.
    if "```json" in text:
        start = text.find("```json") + 7
        tail = text[start:]
        end = tail.find("```")
        text = tail[:end] if end >= 0 else tail
    elif "```" in text:
        start = text.find("```") + 3
        tail = text[start:]
        end = tail.find("```")
        text = tail[:end] if end >= 0 else tail

    text = text.strip()

    # Strip literal "..." ellipsis placeholders the model sometimes emits as
    # "and so on" in arrays / between key-value pairs.  Examples:
    #     [ {...}, ..., {...} ]      → [ {...}, {...} ]
    #     [ {...}, ... ]             → [ {...} ]
    #     { "a": 1, ..., "b": 2 }    → { "a": 1, "b": 2 }
    text = re.sub(r",\s*\.{3,}\s*(?=[}\]])", "", text)   # trailing ", ..."
    text = re.sub(r",\s*\.{3,}\s*,", ",", text)          # mid-list ", ..., "
    text = re.sub(r"\.{3,}\s*,", "", text)               # leading "..., "
    text = re.sub(r"(?<=[{\[])\s*\.{3,}\s*(?=[}\]])", "", text)  # bare "..." inside

    # Isolate the outermost balanced block (strips any prose around it).
    isolated = _find_balanced_json(text)
    if isolated:
        text = isolated

    # Python literals → JSON literals; smart quotes → ascii.
    text = (
        text.replace("None", "null")
            .replace("True", "true")
            .replace("False", "false")
            .replace("“", '"').replace("”", '"')   # smart double quotes
            .replace("‘", "'").replace("’", "'")   # smart single quotes
    )

    # Strip // and /* */ comments (rare but happens).
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)

    # Collapse newlines/tabs so the regex fixers below behave.
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()

    # Drop trailing commas before } or ].
    text = re.sub(r",\s*([}\]])", r"\1", text)

    # Insert commas where adjacent objects / arrays were pasted together.
    text = re.sub(r"}\s*{", "},{", text)
    text = re.sub(r"]\s*\[", "],[", text)
    # Insert commas between value-string and next key-string.
    text = re.sub(r'("(?:[^"\\]|\\.)*")\s+(?=")', r"\1, ", text)

    return text


def _salvage_partial_objects(text: str) -> list[dict] | None:
    """Last-resort: scan ``text`` for any complete ``{...}`` objects.

    Used when the model truncated mid-output (no closing bracket on the
    outer array) — we can still recover the objects it *did* finish
    emitting before being cut off. Returns ``None`` if zero complete
    objects were found.
    """
    if not text:
        return None
    objects: list[dict] = []
    i = 0
    n = len(text)
    while i < n:
        start = text.find("{", i)
        if start < 0:
            break
        depth = 0
        in_str = False
        escape = False
        end = -1
        for j in range(start, n):
            ch = text[j]
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            # Unterminated object — we've reached the truncation point.
            break
        chunk = text[start:end + 1]
        # Apply the same repair to this chunk before parsing.
        repaired_chunk = _repair_json(chunk)
        try:
            obj = json.loads(repaired_chunk)
            if isinstance(obj, dict):
                objects.append(obj)
        except (json.JSONDecodeError, ValueError):
            pass
        i = end + 1
    return objects or None


def extract_json(content: str | None) -> dict | list | None:
    """Parse JSON from an LLM response, repairing common small-model errors.

    Args:
        content: Raw model output (may include prose, markdown fences,
                 trailing junk, etc.).

    Returns:
        Decoded ``dict`` or ``list`` on success. ``None`` if every repair
        attempt fails (we never raise; callers can rely on a None check).
    """
    if not content or not isinstance(content, str):
        return None

    # ── Attempt 1 — fast path. ──
    try:
        raw = content
        if "```json" in raw:
            raw = raw.split("```json", 1)[1]
            if "```" in raw:
                raw = raw.rsplit("```", 1)[0]
        raw = raw.strip()
        raw = raw.replace("None", "null").replace("\n", " ").replace("\r", " ")
        raw = " ".join(raw.split())
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        pass

    # ── Attempt 2 — aggressive repair. ──
    repaired = _repair_json(content)
    try:
        return json.loads(repaired)
    except (json.JSONDecodeError, ValueError):
        pass

    # ── Attempt 3 — json5 fallback (optional dependency). ──
    try:
        import json5  # type: ignore  # noqa: PLC0415
        return json5.loads(repaired)
    except ImportError:
        pass
    except Exception:
        pass

    # ── Attempt 4 — salvage complete objects from a truncated stream. ──
    salvaged = _salvage_partial_objects(content)
    if salvaged:
        # Single object → unwrap; multiple → return as a list.
        return salvaged[0] if len(salvaged) == 1 else salvaged

    # Give up — log a truncated preview so callers can see what came back.
    preview = (repaired or content)[:200]
    logging.error(
        "[json_repair] Failed to extract JSON after all repair attempts. "
        "Preview: %s%s",
        preview,
        "..." if len(repaired or content) > 200 else "",
    )
    return None
