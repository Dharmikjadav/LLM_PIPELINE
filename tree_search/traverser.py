"""
Tree traversal algorithm — the core of the retrieval engine.

Two traversal modes are selected automatically:

  DEEP mode  — tree has children (3+ nodes with children).
    Walk top->bottom: score top-level nodes, LLM selects which to enter,
    recurse into children, stop when leaves reached or confidence threshold met.

  FLAT mode  — tree has no/few children (our real Sun Pharma PDF case).
    Score ALL nodes globally, LLM selects top matches, return them.
    This is the realistic case when Step 2 produces a flat hierarchy.

Speed optimisation:
  When the top candidate's score >= CONFIDENT_THRESHOLD (0.60), the LLM
  selection step is skipped entirely and the top-K scorers are returned
  directly.  This eliminates all Ollama calls for clear-cut queries and
  reduces latency from 90s+ to <1s.

Multi-hop logic:
  When intent.requires_comparison=True OR multiple regions/entities detected,
  run two independent traversals (one per entity branch) and merge results.

Retry logic:
  If first pass yields no results above threshold, relax the threshold by 50%
  and try once more before returning empty.
"""

from __future__ import annotations

from tree_search.llm_reasoner import LLMReasoner
from tree_search.models.search_node import SearchNode
from tree_search.scorer import (
    RELEVANCE_THRESHOLD,
    filter_relevant,
    score_nodes,
)

MAX_DEPTH = 4           # stop recursing beyond this depth
TOP_K_PER_LEVEL = 8    # max siblings scored by LLM per level (was 6)
MAX_SELECTED = 5        # max nodes returned in final result
# Maximum entities to fan out for multi-hop comparison queries
# ("compare China, Japan, India revenue"). Each entity adds 1 LLM call.
MAX_HOP_ENTITIES = 4

# Per-intent confident threshold. The single global 0.60 was rarely hit in
# flat mode (50+ nodes, max raw scores ~0.35-0.45), so the LLM was always
# called and burned 20-30 s. Calibrating per-intent lets metadata lookups
# and financial-metric queries skip the LLM faster, while keeping the
# bar high for explanation queries that benefit from LLM reranking.
CONFIDENT_THRESHOLD_DEFAULT = 0.55
# Lowered by 0.05 across the board so the LLM rerank stops firing on every
# query — flat-mode max raw scores hover at 0.35-0.50, so the prior bar was
# almost never crossed and we paid 20-30s of LLM time per query.
_CONFIDENT_THRESHOLD_BY_INTENT: dict[str, float] = {
    "metadata_lookup":   0.35,
    "page_reference":    0.35,
    "financial_metric":  0.50,
    "table_lookup":      0.50,
    "growth_trend":      0.50,
    "yes_no":            0.50,
    "comparison":        0.55,
    "summary":           0.60,
    "explanation":       0.60,
    "definition":        0.60,
}

# If the top score exceeds the second by this margin, skip the LLM
# regardless of the absolute threshold — a clear winner is a clear
# winner, and the LLM rerank rarely overrides a 0.20-point lead.
_TOP1_DOMINATES_MARGIN = 0.20


def _confident_enough(candidates: list[SearchNode], intent: dict | None = None) -> bool:
    """Return True when the top scorer is clear enough to skip the LLM call.

    Two routes to True:
      (a) absolute — top score >= per-intent threshold
      (b) relative — top score is at least 0.20 above the runner-up
    """
    if not candidates:
        return False
    top = candidates[0].score
    intent_label = (intent or {}).get("intent", "") if intent else ""
    threshold = _CONFIDENT_THRESHOLD_BY_INTENT.get(
        intent_label, CONFIDENT_THRESHOLD_DEFAULT,
    )
    if top >= threshold:
        return True
    if len(candidates) >= 2:
        runner_up = candidates[1].score
        if (top - runner_up) >= _TOP1_DOMINATES_MARGIN and top > 0.0:
            return True
    return False


def traverse(
    top_nodes: list[SearchNode],
    intent: dict,
    reasoner: LLMReasoner,
    total_pages: int = 1,
) -> tuple[list[SearchNode], list[str]]:
    """Main entry point: traverse the tree and return (selected_nodes, search_path).

    Automatically chooses DEEP vs FLAT mode and handles multi-hop queries.
    """
    mode = _detect_mode(top_nodes)

    if intent.get("requires_comparison") and _has_multiple_entities(intent):
        return _multi_hop_traverse(top_nodes, intent, reasoner, mode, total_pages)

    nodes, path = _single_traverse(top_nodes, intent, reasoner, mode)

    # Retry with relaxed threshold if nothing found.
    if not nodes:
        nodes, path = _single_traverse(
            top_nodes, intent, reasoner, mode,
            threshold=RELEVANCE_THRESHOLD * 0.5,
        )

    return nodes, path


# ── Single traversal ───────────────────────────────────────────────────────────

def _single_traverse(
    top_nodes: list[SearchNode],
    intent: dict,
    reasoner: LLMReasoner,
    mode: str,
    threshold: float = RELEVANCE_THRESHOLD,
) -> tuple[list[SearchNode], list[str]]:
    if mode == "flat":
        return _flat_traverse(top_nodes, intent, reasoner, threshold)
    return _deep_traverse(top_nodes, intent, reasoner, threshold, depth=0, path=[])


def _flat_traverse(
    all_nodes: list[SearchNode],
    intent: dict,
    reasoner: LLMReasoner,
    threshold: float,
) -> tuple[list[SearchNode], list[str]]:
    """Score all nodes globally, select the best, return them."""
    scored = score_nodes(all_nodes, intent)
    relevant = filter_relevant(scored, threshold)

    if not relevant:
        relevant = scored[:3]  # always return something

    candidates = relevant[:TOP_K_PER_LEVEL]

    # Skip LLM when the top scorer is already very confident (per-intent
    # threshold OR a 0.20-point margin over the runner-up).
    if _confident_enough(candidates, intent):
        selected = candidates[:MAX_SELECTED]
        path = [n.title for n in selected[:3]]
        return selected, path

    # LLM narrows from top-K candidates.
    selected, _ = reasoner.select_nodes(candidates, intent, max_select=MAX_SELECTED)
    path = [n.title for n in selected[:3]]
    return selected, path


def _deep_traverse(
    nodes: list[SearchNode],
    intent: dict,
    reasoner: LLMReasoner,
    threshold: float,
    depth: int,
    path: list[str],
) -> tuple[list[SearchNode], list[str]]:
    """Recursive BFS-style traversal with optional LLM guidance at each level."""
    if depth > MAX_DEPTH or not nodes:
        return [], path

    # Score this level's siblings.
    scored = score_nodes(nodes, intent)
    relevant = filter_relevant(scored, threshold)

    if not relevant:
        return [], path

    candidates = relevant[:TOP_K_PER_LEVEL]

    # Skip LLM when the winner is obvious (per-intent threshold OR
    # 0.20-point margin over the runner-up).
    if _confident_enough(candidates, intent):
        selected = candidates[:3]
    else:
        selected, _ = reasoner.select_nodes(candidates, intent, max_select=3)

    results: list[SearchNode] = []
    current_path = list(path)

    for node in selected:
        current_path.append(node.title)

        if not node.children:
            results.append(node)
        else:
            scored_children = score_nodes(node.children, intent)

            # Skip LLM for child selection when winner is obvious. Pass the
            # SORTED list — _confident_enough needs candidates[0] to be the
            # top scorer for the margin check to be meaningful.
            if _confident_enough(scored_children, intent):
                child_selected = scored_children[:3]
                child_reasoning = ""
            else:
                child_selected, child_reasoning = reasoner.select_children(node, intent, max_select=3)

            if child_selected:
                child_results, child_path = _deep_traverse(
                    child_selected, intent, reasoner, threshold,
                    depth + 1, list(current_path),
                )
                if child_results:
                    results.extend(child_results)
                    current_path = child_path
                else:
                    results.append(node)
            else:
                results.append(node)

    return results[:MAX_SELECTED], current_path


# ── Multi-hop traversal ────────────────────────────────────────────────────────

def _multi_hop_traverse(
    top_nodes: list[SearchNode],
    intent: dict,
    reasoner: LLMReasoner,
    mode: str,
    total_pages: int,
) -> tuple[list[SearchNode], list[str]]:
    """Run one traversal per detected entity branch, merge results."""
    entities = intent.get("entities", {})
    regions  = entities.get("regions", [])
    metrics  = entities.get("metrics", [])

    branch_entities = regions if regions else metrics
    if not branch_entities or len(branch_entities) < 2:
        return _single_traverse(top_nodes, intent, reasoner, mode)

    all_results: list[SearchNode] = []
    all_paths: list[str] = []

    for entity in branch_entities[:MAX_HOP_ENTITIES]:
        sub_intent = _sub_intent(intent, entity)
        nodes, path = _single_traverse(top_nodes, sub_intent, reasoner, mode)
        all_results.extend(nodes)
        all_paths.extend([f"[{entity}]"] + path)

    seen: set[str] = set()
    deduped: list[SearchNode] = []
    for n in all_results:
        if n.node_id not in seen:
            seen.add(n.node_id)
            deduped.append(n)

    return deduped[:MAX_SELECTED], all_paths


# ── Helpers ───────────────────────────────────────────────────────────────────

def _detect_mode(nodes: list[SearchNode]) -> str:
    """Return 'deep' if the tree has meaningful children, else 'flat'."""
    nodes_with_children = sum(1 for n in nodes if n.children)
    return "deep" if nodes_with_children >= 3 else "flat"


def _has_multiple_entities(intent: dict) -> bool:
    """Return True if the query involves multiple entity instances."""
    entities = intent.get("entities", {})
    for vals in entities.values():
        if len(vals) >= 2:
            return True
    return False


def _sub_intent(intent: dict, focus_entity: str) -> dict:
    """Clone intent with extra keywords focused on one entity."""
    sub = dict(intent)
    extra_kw = [focus_entity.lower()] + intent.get("keywords", [])
    sub["keywords"] = list(dict.fromkeys(extra_kw))[:8]
    sub["likely_sections"] = [
        s for s in intent.get("likely_sections", [])
        if focus_entity.lower() in s.lower()
    ] or intent.get("likely_sections", [])
    return sub


def compute_page_range(nodes: list[SearchNode]) -> dict[str, int]:
    """Union of all page ranges of selected nodes."""
    if not nodes:
        return {"start": 0, "end": 0}
    start = min(n.start_page for n in nodes)
    end   = max(n.end_page   for n in nodes)
    return {"start": start, "end": end}


def compute_confidence(nodes: list[SearchNode], mode: str) -> float:
    """Overall confidence based on node scores and tree mode."""
    if not nodes:
        return 0.0
    avg_score  = sum(n.score for n in nodes) / len(nodes)
    mode_boost = 0.05 if mode == "deep" else 0.0
    return min(avg_score + mode_boost, 1.0)


def build_search_path(nodes: list[SearchNode]) -> list[str]:
    """Reconstruct a breadcrumb path from the selected nodes' titles."""
    seen: set[str] = set()
    path: list[str] = []
    for node in nodes:
        t = node.title
        if t not in seen:
            seen.add(t)
            path.append(t)
    return path
