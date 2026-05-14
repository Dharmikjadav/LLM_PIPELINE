"""
Deduplicator for overlapping tables extracted by multiple methods.

When camelot, pdfplumber, and OCR all run on the same page they may detect the
same physical table. This module clusters tables by bbox overlap (IoU) and keeps
the highest-confidence representative from each cluster, merging keywords.
"""

from __future__ import annotations

from table_engine import config
from table_engine.models.table_data import ExtractedTable


def compute_iou(bbox_a: list[float], bbox_b: list[float]) -> float:
    """Compute Intersection-over-Union for two [x0, y0, x1, y1] bboxes.

    Returns 0.0 if either bbox is degenerate (zero area).
    """
    ax0, ay0, ax1, ay1 = bbox_a
    bx0, by0, bx1, by1 = bbox_b

    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)

    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def deduplicate(tables: list[ExtractedTable]) -> list[ExtractedTable]:
    """Remove duplicate tables that overlap significantly.

    Algorithm:
    1. Build overlap clusters: two tables belong to the same cluster if their
       IoU exceeds BBOX_IOU_THRESHOLD.
    2. From each cluster keep the table with the highest confidence.
    3. Merge keywords from all tables in the cluster into the winner.

    Args:
        tables: All tables found on a page (from any extractor).

    Returns:
        Deduplicated list, one representative per physical table.
    """
    if not tables:
        return []

    threshold = config.BBOX_IOU_THRESHOLD
    n = len(tables)
    # Union-Find for clustering.
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            if compute_iou(tables[i].bbox, tables[j].bbox) >= threshold:
                union(i, j)

    # Group by cluster root.
    clusters: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        clusters.setdefault(root, []).append(i)

    result: list[ExtractedTable] = []
    for indices in clusters.values():
        # Best = highest confidence.
        best_idx = max(indices, key=lambda i: tables[i].confidence)
        winner = tables[best_idx]
        # Merge keywords from all cluster members.
        merged_kws: set[str] = set(winner.keywords)
        for i in indices:
            if i != best_idx:
                merged_kws.update(tables[i].keywords)
        winner.keywords = sorted(merged_kws)
        result.append(winner)

    return result
