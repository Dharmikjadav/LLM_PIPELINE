"""
Extract searchable keywords from an ImageAnalysis for tree-search integration.
"""

from __future__ import annotations

import re
import string

from vision_engine.models.image_analysis import ImageAnalysis

_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "of", "and", "or", "in", "to", "for", "with",
    "by", "at", "on", "is", "are", "was", "were", "be", "been",
    "being", "as", "it", "its", "this", "that", "from", "into",
    "which", "when", "where", "how", "what", "who",
})


def extract_keywords(analysis: ImageAnalysis) -> list[str]:
    """Extract and deduplicate keywords from the analysis fields.

    Sources:
    - visual_type words
    - title words
    - x_axis / y_axis / legend label words
    - insight sentence words
    - key_value label words

    Updates ``analysis.keywords`` in-place and returns the list.
    """
    tokens: set[str] = set()

    def _add(text: str) -> None:
        for word in re.split(r"[\s/\W]+", text.lower()):
            word = word.strip(string.punctuation)
            if len(word) > 2 and word not in _STOPWORDS:
                tokens.add(word)

    # Visual type (replace underscores with spaces → adds both forms).
    _add(analysis.visual_type.replace("_", " "))
    tokens.add(analysis.visual_type)

    # Title.
    _add(analysis.title)

    # Axis / legend labels.
    for v in analysis.labels.values():
        _add(v)

    # Insights.
    for insight in analysis.insights:
        _add(insight)

    # Key-value labels (not values — values are usually numbers).
    for kv in analysis.key_values:
        _add(kv.get("label", ""))

    # Units-like words from summary.
    if analysis.summary:
        _add(analysis.summary[:200])

    analysis.keywords = sorted(tokens)
    return analysis.keywords
