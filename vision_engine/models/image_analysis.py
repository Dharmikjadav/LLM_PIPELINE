"""
ImageAnalysis dataclass — canonical output of the Vision Understanding Engine.

Every image/chart/diagram analysed by the engine is represented as one instance
of this class, regardless of whether understanding came from Ollama, OCR-only,
or rule-based classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# All valid visual type labels.
VISUAL_TYPES: tuple[str, ...] = (
    "bar_chart", "line_chart", "pie_chart", "scatter_chart",
    "table_image", "diagram", "infographic", "photo",
    "logo", "screenshot", "signature", "unknown",
)


@dataclass
class ImageAnalysis:
    image_id: str                        # "img_022_001" (page_idx)
    page_number: int                     # 1-based
    image_path: str                      # absolute path to PNG
    bbox: list[float]                    # [x0, y0, x1, y1] PDF points
    visual_type: str                     # one of VISUAL_TYPES
    title: str                           # chart title or ""
    summary: str                         # one-paragraph human-readable summary
    labels: dict[str, str]               # {"x_axis": "...", "y_axis": "...", ...}
    key_values: list[dict[str, str]]     # [{"label": "Asia", "value": "20%"}, ...]
    insights: list[str]                  # ["Asia leads growth", ...]
    ocr_text: str                        # raw PaddleOCR text from the image
    confidence: float                    # 0.0–1.0
    analysis_method: str                 # "ollama_vision"|"ocr_only"|"rule_based"
    model_used: str                      # "llava"|"moondream"|etc., or ""
    keywords: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Structured chart shape — populated by the vision LLM when the image is a
    # chart. Empty for non-chart images. ``chart_type`` matches one of
    # VISUAL_TYPES; ``x_axis`` is the category axis label (e.g. "Year");
    # ``series`` is a list of named numeric arrays
    # ``[{"name": "Revenue", "values": [1200, 1500, 1900]}, ...]``;
    # ``trend`` is a short qualitative label such as "increasing".
    chart_type: str = ""
    x_axis: str = ""
    series: list[dict[str, Any]] = field(default_factory=list)
    trend: str = ""
    # Diagram structure — populated by the vision LLM when the image is a
    # flowchart, architecture diagram, or other component-and-edge graphic.
    # Empty for non-diagram images. ``diagram_type`` is one of
    # ``flowchart`` | ``architecture`` | ``org_chart`` | ``sequence`` |
    # ``network`` | ``unknown``. ``components`` lists labelled nodes
    # ``[{"id": "A", "label": "Database", "kind": "storage|process|input|output|decision"}]``.
    # ``edges`` lists directed relationships
    # ``[{"from": "A", "to": "B", "label": "queries", "directed": true}]``.
    # ``flow_direction`` is a short label like ``top_to_bottom`` /
    # ``left_to_right`` / ``radial`` / ``mixed``.
    diagram_type: str = ""
    components: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    flow_direction: str = ""
    # Dashboard / infographic shape — populated by the vision LLM when the
    # page shows KPI tiles grouped by category column (e.g. annual-report
    # "performance highlights" pages). Empty for non-dashboard images.
    # Schema mirrors what the prompt asks for:
    #   [{"name": "FINANCIAL",
    #     "items": [{"label": "Total income", "value": "₹9,550", "unit": "crores"}, ...]}]
    # The flat ``key_values`` field is also populated with every item from
    # ``categories`` (with an extra ``category`` key) so consumers that
    # don't know about ``categories`` still see every datapoint.
    categories: list[dict[str, Any]] = field(default_factory=list)

    # ── Serialisation ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict matching the required output schema."""
        return {
            # Core identification
            "image_id":        self.image_id,
            "page_number":     self.page_number,
            "image_path":      self.image_path,
            "bbox":            self.bbox,
            # Visual understanding
            "type":            self.visual_type,   # matches user-specified schema key
            "title":           self.title,
            "summary":         self.summary,
            "labels":          self.labels,
            "key_values":      self.key_values,
            "insights":        self.insights,
            # Supporting data
            "ocr_text":        self.ocr_text,
            "confidence":      round(self.confidence, 4),
            "analysis_method": self.analysis_method,
            "model_used":      self.model_used,
            "keywords":        self.keywords,
            "metadata":        self.metadata,
            # Structured chart shape (populated by vision LLM for charts).
            "chart_type":      self.chart_type,
            "x_axis":          self.x_axis,
            "series":          self.series,
            "trend":           self.trend,
            # Structured diagram shape (populated for flowcharts, etc.).
            "diagram_type":    self.diagram_type,
            "components":      self.components,
            "edges":           self.edges,
            "flow_direction":  self.flow_direction,
            # Dashboard / infographic shape (populated for KPI-tile pages).
            "categories":      self.categories,
        }

    # ── Factory ────────────────────────────────────────────────────────────────

    @staticmethod
    def from_image_meta(
        image_dict: dict[str, Any],
        page_num: int,
        idx: int,
    ) -> "ImageAnalysis":
        """Build a blank ImageAnalysis shell from an existing image metadata dict.

        The dict must have at minimum: path, bbox, width, height, index.
        All analysis fields start empty — the engine fills them in.
        """
        return ImageAnalysis(
            image_id=f"img_{page_num:03d}_{idx:03d}",
            page_number=page_num,
            image_path=image_dict.get("path", ""),
            bbox=image_dict.get("bbox", [0.0, 0.0, 0.0, 0.0]),
            visual_type="unknown",
            title="",
            summary="",
            labels={},
            key_values=[],
            insights=[],
            ocr_text="",
            confidence=0.0,
            analysis_method="rule_based",
            model_used="",
            metadata={
                "width":        image_dict.get("width", 0),
                "height":       image_dict.get("height", 0),
                "original_idx": image_dict.get("index", idx),
            },
        )
