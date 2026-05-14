"""
Parse and validate raw LLM responses from the vision model.

Vision models often wrap JSON in markdown fences or add prose preambles.
This module strips those and extracts the first valid JSON object.
"""

from __future__ import annotations

import warnings
from typing import Any

from lib.json_repair import extract_json
from vision_engine import config
from vision_engine.models.image_analysis import ImageAnalysis, VISUAL_TYPES


def parse_vision_response(raw_text: str) -> dict[str, Any] | None:
    """Extract and parse a JSON object from a raw vision-model response.

    Delegates to ``lib.json_repair.extract_json`` so the same robust repair
    logic that ``pageindex_core`` uses also covers vision output. If the
    model wraps the result in a top-level array (a common llava behaviour),
    we unwrap the first dict element.

    Args:
        raw_text: The full string returned by the vision model.

    Returns:
        Parsed dict on success, None if no valid JSON could be recovered.
    """
    if not raw_text or not raw_text.strip():
        return None

    parsed = extract_json(raw_text)
    if parsed is None:
        warnings.warn(
            f"[result_parser] Could not parse JSON from response: {raw_text[:120]!r}"
        )
        return None

    # Vision schema is a single object; unwrap if wrapped in a one-element array.
    if isinstance(parsed, list):
        parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else None

    return parsed if isinstance(parsed, dict) else None


def validate_and_fill(parsed: dict[str, Any]) -> dict[str, Any]:
    """Ensure all expected keys exist with sensible defaults.

    Args:
        parsed: Dict extracted from the model response.

    Returns:
        Normalised dict with all required keys.
    """
    # Visual type: must be in the allowed set.
    v_type = str(parsed.get("type", "unknown")).lower().strip()
    if v_type not in VISUAL_TYPES:
        v_type = "unknown"

    # ── categories: dashboard / infographic shape ────────────────────────────
    # Each category is a column on a KPI dashboard page. Items inside are the
    # individual tiles. We preserve the structured shape AND flatten every
    # item into key_values below so consumers that don't know about
    # categories still see every datapoint (with category tagged on each).
    raw_categories = parsed.get("categories", [])
    categories: list[dict[str, Any]] = []
    flattened_from_categories: list[dict[str, str]] = []
    if isinstance(raw_categories, list):
        # Hard cap: pages rarely have more than 8 logical column groups;
        # bound for prompt-injection / runaway-output protection.
        for cat in raw_categories[:8]:
            if not isinstance(cat, dict):
                continue
            cat_name = str(cat.get("name", cat.get("label", ""))).strip()
            raw_items = cat.get("items", [])
            cat_items: list[dict[str, str]] = []
            if isinstance(raw_items, list):
                for it in raw_items[:24]:
                    if not isinstance(it, dict):
                        continue
                    label = str(it.get("label", it.get("key", it.get("name", "")))).strip()
                    value = str(it.get("value", it.get("val", ""))).strip()
                    unit  = str(it.get("unit", "")).strip()
                    if not label and not value:
                        continue
                    cat_items.append({"label": label, "value": value, "unit": unit})
                    # Flat mirror — used when ``categories`` is empty or by
                    # downstream code that only knows about ``key_values``.
                    flattened_from_categories.append({
                        "label":    label,
                        "value":    value,
                        "unit":     unit,
                        "category": cat_name,
                    })
            if cat_name or cat_items:
                categories.append({"name": cat_name, "items": cat_items})

    # key_values: must be list of dicts with "label" + "value" (+ optional
    # "unit" and "category" added by the dashboard prompt). When the model
    # returned a populated ``categories`` field but an empty ``key_values``,
    # use the flattened category items so downstream code that only reads
    # key_values still sees every datapoint.
    raw_kv = parsed.get("key_values", [])
    key_values: list[dict[str, str]] = []
    if isinstance(raw_kv, list):
        for item in raw_kv[: config.MAX_KEY_VALUES]:
            if isinstance(item, dict):
                label = str(item.get("label", item.get("key", item.get("name", ""))))
                value = str(item.get("value", item.get("val", "")))
                kv: dict[str, str] = {"label": label, "value": value}
                unit = str(item.get("unit", "")).strip()
                if unit:
                    kv["unit"] = unit
                cat = str(item.get("category", "")).strip()
                if cat:
                    kv["category"] = cat
                key_values.append(kv)
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                key_values.append({"label": str(item[0]), "value": str(item[1])})

    # Backfill from categories when the model populated categories but left
    # key_values empty (a common shape for the new dashboard prompt).
    if not key_values and flattened_from_categories:
        key_values = flattened_from_categories[: config.MAX_KEY_VALUES]

    # Insights: must be list of strings.
    raw_ins = parsed.get("insights", [])
    insights: list[str] = []
    if isinstance(raw_ins, list):
        for item in raw_ins[: config.MAX_INSIGHTS]:
            if isinstance(item, str) and item.strip():
                insights.append(item.strip())

    # Labels: must be a flat dict of strings.
    raw_labels = parsed.get("labels", {})
    labels: dict[str, str] = {}
    if isinstance(raw_labels, dict):
        for k, v in raw_labels.items():
            labels[str(k)] = str(v) if v else ""

    # Confidence: float 0–1. Default to 0.7 when the model returned actual
    # content but omitted the confidence field — otherwise we'd report
    # ``conf=0.00`` even though the chart was extracted successfully.
    raw_conf = parsed.get("confidence")
    has_content = (
        v_type not in ("unknown", "")
        or bool(key_values)
        or bool(categories)
        or bool(insights)
        or bool(str(parsed.get("title", "")).strip())
    )
    if raw_conf is None:
        confidence = 0.7 if has_content else 0.0
    else:
        try:
            confidence = float(raw_conf)
            confidence = max(0.0, min(1.0, confidence))
            # If the model defaulted to 0.0 but did extract content, bump it.
            if confidence == 0.0 and has_content:
                confidence = 0.7
        except (TypeError, ValueError):
            confidence = 0.7 if has_content else 0.0

    # Structured chart fields. The model may return ``x_axis`` either as a
    # string holding a JSON-list literal, or as an actual JSON list — accept
    # both. ``series`` items keep only ``name`` + ``values`` (list of numbers).
    chart_type = str(parsed.get("chart_type", "")).strip().lower()
    if chart_type and chart_type not in VISUAL_TYPES:
        chart_type = ""

    raw_x = parsed.get("x_axis", "")
    if isinstance(raw_x, list):
        import json as _json
        try:
            x_axis = _json.dumps([str(v) for v in raw_x], ensure_ascii=False)
        except Exception:
            x_axis = ""
    else:
        x_axis = str(raw_x or "").strip()

    raw_series = parsed.get("series", [])
    series: list[dict[str, Any]] = []
    if isinstance(raw_series, list):
        for item in raw_series[:8]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", item.get("label", ""))).strip()
            raw_vals = item.get("values", [])
            values: list[float] = []
            if isinstance(raw_vals, list):
                for v in raw_vals[:32]:
                    try:
                        values.append(float(v))
                    except (TypeError, ValueError):
                        continue
            if name or values:
                series.append({"name": name, "values": values})

    trend_raw = str(parsed.get("trend", "")).strip().lower()
    trend = trend_raw if trend_raw in ("increasing", "decreasing", "flat", "mixed", "na") else ""

    # Diagram structure — populated for flowcharts / architecture diagrams.
    # Mirror the chart-field validation pattern; cap counts to bound payload.
    _ALLOWED_DIAGRAM_TYPES = (
        "flowchart", "architecture", "org_chart", "sequence", "network", "unknown",
    )
    _ALLOWED_FLOW_DIRS = (
        "top_to_bottom", "left_to_right", "bottom_to_top",
        "right_to_left", "radial", "mixed",
    )
    _ALLOWED_KINDS = (
        "storage", "process", "input", "output", "decision",
        "service", "actor", "other",
    )

    diagram_type_raw = str(parsed.get("diagram_type", "")).strip().lower()
    diagram_type = diagram_type_raw if diagram_type_raw in _ALLOWED_DIAGRAM_TYPES else ""
    if diagram_type == "unknown":
        diagram_type = ""  # collapse "unknown" to empty so callers can use truthiness

    raw_components = parsed.get("components", [])
    components: list[dict[str, Any]] = []
    if isinstance(raw_components, list):
        seen_ids: set[str] = set()
        for item in raw_components[:30]:
            if not isinstance(item, dict):
                continue
            cid = str(item.get("id", "")).strip()
            label = str(item.get("label", item.get("name", ""))).strip()
            kind_raw = str(item.get("kind", "")).strip().lower()
            kind = kind_raw if kind_raw in _ALLOWED_KINDS else "other"
            if not cid or cid in seen_ids:
                continue
            if not label:
                continue
            seen_ids.add(cid)
            components.append({"id": cid, "label": label, "kind": kind})

    raw_edges = parsed.get("edges", [])
    edges_out: list[dict[str, Any]] = []
    if isinstance(raw_edges, list):
        valid_ids = {c["id"] for c in components}
        for item in raw_edges[:60]:
            if not isinstance(item, dict):
                continue
            efrom = str(item.get("from", item.get("source", ""))).strip()
            eto   = str(item.get("to",   item.get("target", ""))).strip()
            label = str(item.get("label", "")).strip()
            directed = item.get("directed")
            if not efrom or not eto:
                continue
            # Drop edges that reference unknown components — keeps the
            # graph self-consistent for downstream reasoning.
            if valid_ids and (efrom not in valid_ids or eto not in valid_ids):
                continue
            edges_out.append({
                "from":     efrom,
                "to":       eto,
                "label":    label,
                "directed": bool(directed) if directed is not None else True,
            })

    flow_dir_raw = str(parsed.get("flow_direction", "")).strip().lower()
    flow_direction = flow_dir_raw if flow_dir_raw in _ALLOWED_FLOW_DIRS else ""

    return {
        "type":           v_type,
        "title":          str(parsed.get("title", "")).strip(),
        "summary":        str(parsed.get("summary", "")).strip(),
        "labels":         labels,
        "key_values":     key_values,
        "insights":       insights,
        "confidence":     confidence,
        "chart_type":     chart_type,
        "x_axis":         x_axis,
        "series":         series,
        "trend":          trend,
        "diagram_type":   diagram_type,
        "components":     components,
        "edges":          edges_out,
        "flow_direction": flow_direction,
        "categories":     categories,
    }


def apply_to_analysis(
    analysis: ImageAnalysis,
    parsed: dict[str, Any],
    model_name: str,
) -> ImageAnalysis:
    """Apply a validated parsed dict to an ImageAnalysis object.

    Args:
        analysis:   The ImageAnalysis shell to populate.
        parsed:     Validated dict from validate_and_fill().
        model_name: The Ollama model that produced this response.

    Returns:
        Mutated ImageAnalysis (in-place, also returned for chaining).
    """
    filled = validate_and_fill(parsed)
    analysis.visual_type     = filled["type"]
    analysis.title           = filled["title"]
    analysis.summary         = filled["summary"]
    analysis.labels          = filled["labels"]
    analysis.key_values      = filled["key_values"]
    analysis.insights        = filled["insights"]
    analysis.confidence      = filled["confidence"]
    analysis.chart_type      = filled["chart_type"]
    analysis.x_axis          = filled["x_axis"]
    analysis.series          = filled["series"]
    analysis.trend           = filled["trend"]
    analysis.diagram_type    = filled["diagram_type"]
    analysis.components      = filled["components"]
    analysis.edges           = filled["edges"]
    analysis.flow_direction  = filled["flow_direction"]
    analysis.categories      = filled["categories"]
    analysis.analysis_method = "ollama_vision"
    analysis.model_used      = model_name
    return analysis


def merge_ocr_into_analysis(analysis: ImageAnalysis) -> ImageAnalysis:
    """Back-fill gaps in analysis using already-stored OCR text.

    Called after both LLM and OCR have run. If the LLM failed to produce a
    useful summary/title, derive a minimal one from the OCR text.

    Args:
        analysis: ImageAnalysis with ocr_text already set.

    Returns:
        Mutated analysis (in-place, also returned for chaining).
    """
    ocr = analysis.ocr_text.strip()
    if not ocr:
        return analysis

    # Fill empty title from first OCR line.
    if not analysis.title:
        first_line = ocr.split("\n")[0].strip()
        if first_line and len(first_line) <= 120:
            analysis.title = first_line

    # Fill empty summary from OCR text.
    if not analysis.summary and analysis.analysis_method != "ollama_vision":
        snippet = ocr[:300].replace("\n", " ")
        analysis.summary = f"Text content: {snippet}"
        analysis.analysis_method = "ocr_only"
        analysis.confidence = max(analysis.confidence,
                                  config.METHOD_CONFIDENCE["ocr_only"])

    return analysis
