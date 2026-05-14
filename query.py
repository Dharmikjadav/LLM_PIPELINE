"""
Single-command query over an indexed PDF — single-doc OR multi-doc corpus.

Single-doc mode (legacy)
────────────────────────
    python query.py --query "What is Asia revenue growth?"

Multi-doc mode (Phase A)
────────────────────────
    python query.py --corpus-dir corpus --query "What was Sun Pharma's CIN?"

Either way the flow is:
    [0] metadata fast-path (CIN / Scrip / GSTIN / Email / ...)
    [1] query_engine     → intent + keywords + entities
    [2] (multi-doc only) document selection — pick top-K relevant docs
    [3] tree_search      → relevant nodes per doc
    [3b] page_scanner    → keyword-density fallback per doc
    [4] qa_engine        → final answer with [doc_id: page] citations
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# ── Fully-offline mode — MUST run before any heavy import ────────────────────
# See lib/offline_guard.py for the full list of env vars + rationale.
from lib.offline_guard import activate_offline_mode  # noqa: E402
activate_offline_mode()

# Windows console defaults to cp1252, which can't encode ₹ (₹), © (©),
# ™ (™), etc. Any verbose / debug-evidence print containing these chars
# raises UnicodeEncodeError, which the per-doc worker catches as a generic
# failure and reports "querying <doc> failed" — masking the real evidence and
# making every query return "Not found in document." Reconfigure stdout/stderr
# to UTF-8 unconditionally; this is a no-op on POSIX where it's already UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from query_engine.engine import QueryEngine
from tree_search.searcher import TreeSearcher
from tree_search.page_scanner import augment_with_keyword_pages
from qa_engine.engine import QAEngine

# Concurrency for per-doc retrieval+QA in corpus mode. Ollama serializes
# inference internally on CPU, but 4 in-flight doc queries overlap their
# disk reads (page_loader + table loader + image loader), tree-search
# scoring, and prompt assembly. Empirically 4 cuts wall time on a 5-doc
# corpus by ~35-50% without OOMing a 16GB box.
CORPUS_QUERY_WORKERS = 4
from lib.kpi_lookup import (
    lookup as kpi_lookup,
    looks_like_kpi_query,
)
from lib.metadata_lookup import (
    lookup as metadata_lookup,
    looks_like_metadata_query,
    lookup_in_corpus,
)
from lib.corpus import load_corpus, select_documents
from lib.query_router import describe_route, route_query, ROUTE_KPI
from lib.kpi_loader import (
    load_kpis, search_kpis, format_kpi_block,
    compute_facts, format_computed_facts, query_wants_reasoning,
    format_multi_doc_kpi_block, compute_multi_doc_facts,
    format_multi_doc_facts, query_wants_cross_doc,
    load_page_summaries, format_page_snapshots_block,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _print_answer(answer: str, sources, confidence: float, doc_id: str | None = None) -> None:
    if answer:
        print(f"\nFinal Answer: {answer}")
    if sources:
        cites = []
        for s in sources:
            parts: list[str] = []
            if doc_id:
                parts.append(doc_id)
            parts.append(f"Page {s.page}")
            if s.element:
                parts.append(s.element)
            cites.append(" / ".join(parts))
        print(f"Source: {', '.join(cites)}")
    else:
        print("Source: (none)")
    print(f"Confidence: {confidence:.2f}")


def _query_one_document(
    args: argparse.Namespace,
    intent_dict: dict,
    intent_keywords: list[str],
    pages_dir: str,
    tree_path: str,
    tables_dir: str,
    images_dir: str,
    budget_overrides: dict | None = None,
    prepended_evidence: str = "",
    kpi_dir: str | None = None,
):
    """Run tree-search + page-scanner + qa_engine against one set of paths."""
    # ── Multi-hop planner (opt-in via --multi-hop) ──────────────────────
    # Decompose complex queries into sub-questions before tree search,
    # then prepend the plan + intermediate findings to evidence so the
    # final QA model sees a structured "what each step found" block.
    # KPI fast-path queries don't reach this function (they short-
    # circuit in main()), so the planner only fires on tree-routed work.
    plan_block = ""
    if getattr(args, "multi_hop", False):
        try:
            from qa_engine.planner import MultiHopPlanner  # noqa: PLC0415
            planner_model = getattr(args, "multi_hop_model", None) or args.model
            planner = MultiHopPlanner(
                model=planner_model,
                host=args.ollama_host,
                timeout=max(60, args.tree_timeout),
            )
            sub_qs = planner.plan(args.query, intent_dict)
            if sub_qs:
                sub_answers = planner.gather(
                    sub_qs,
                    tree_path=tree_path,
                    pages_dir=pages_dir,
                    tables_dir=tables_dir,
                    images_dir=images_dir,
                    kpi_dir=kpi_dir,
                    verbose=args.verbose,
                )
                plan_block = planner.synthesize(args.query, sub_answers)
                if args.verbose:
                    answered = sum(1 for a in sub_answers if a.short_finding)
                    print(f"  [multi-hop] decomposed into "
                          f"{len(sub_qs)} sub-question(s); "
                          f"{answered} answered "
                          f"(planner={planner_model})")
        except Exception as exc:  # noqa: BLE001 — never block the query
            import warnings as _w  # noqa: PLC0415
            _w.warn(f"[query] multi-hop planner failed; falling back: {exc}")
            plan_block = ""

    search_result = TreeSearcher(model=args.model, timeout=args.tree_timeout).search(
        intent=intent_dict,
        tree_path=tree_path,
        verbose=args.verbose,
    )
    augment_with_keyword_pages(
        search_result,
        pages_dir=pages_dir,
        keywords=intent_keywords,
        query=args.query,                # phrase-match bonus
        verbose=args.verbose,
    )

    # ── Cross-page relationship expansion ────────────────────────────────
    # When the query asks for comparison or carries multiple entities,
    # follow the relationship index built at indexing time to widen the
    # candidate page pool. Bounded by the existing top-k caps in
    # qa_engine; only the candidate pool grows here, not the final prompt.
    if not getattr(args, "no_relationships", False):
        try:
            import os as _os  # noqa: PLC0415
            from lib.relationship_expansion import expand, should_expand  # noqa: PLC0415
            rel_path = _os.path.join(pages_dir, "relationships.json")
            route = (intent_dict.get("metadata") or {}).get("route", "ROUTE_DEFAULT")
            if _os.path.exists(rel_path) and should_expand(intent_dict, route):
                _, n_added = expand(
                    selected_nodes=search_result.selected_nodes,
                    intent=intent_dict,
                    relationships_path=rel_path,
                    verbose=args.verbose,
                )
                if args.verbose and n_added:
                    print(f"  [relationships] expanded selected_nodes by "
                          f"{n_added} page(s) via comparison/multi-entity "
                          f"intent (route={route})")
        except Exception as exc:  # noqa: BLE001 — never break the query
            import warnings as _w  # noqa: PLC0415
            _w.warn(f"[query] relationship expansion failed: {exc}")

    # ── Hybrid semantic re-ranker (opt-in via --hybrid) ──────────────────
    # PageIndex remains primary: tree search above produced the candidate
    # set. The reranker only re-orders selected_nodes by blending the
    # PageIndex score with semantic similarity from BGE-M3 + CLIP. Falls
    # back gracefully when deps aren't installed.
    if getattr(args, "hybrid", False):
        from hybrid_retrieval import HYBRID_AVAILABLE, MISSING_DEPS  # noqa: PLC0415
        if not HYBRID_AVAILABLE:
            print(
                f"[hybrid] dependencies missing: {MISSING_DEPS}. "
                f"Install with `pip install -r hybrid_retrieval/requirements.txt`. "
                f"Falling back to PageIndex-only.",
                file=sys.stderr,
            )
        else:
            try:
                from hybrid_retrieval import HybridReranker  # noqa: PLC0415
                import os as _os  # noqa: PLC0415
                # Reuse the kpi_dir's parent or pages_dir as a stable doc_id —
                # corpus-mode passes a per-doc value; single-doc mode falls
                # back to the pages_dir basename.
                doc_id = getattr(args, "_hybrid_doc_id", None) \
                    or _os.path.basename(_os.path.normpath(pages_dir)) or "doc"
                reranked = HybridReranker(
                    semantic_weight=args.semantic_weight,
                ).rerank(
                    search_result=search_result.to_dict(),
                    intent=intent_dict,
                    doc_id=doc_id,
                    pages_dir=pages_dir,
                    tables_dir=tables_dir,
                    images_dir=images_dir,
                    pdf_path=getattr(args, "_hybrid_pdf_path", None),
                    verbose=args.verbose,
                )
                # Apply the reranker's score deltas back to the original
                # SearchNode dataclasses so downstream consumers (page_loader,
                # qa_engine, validators) keep all the dataclass metadata
                # (children, tables, images, score_breakdown). The reranker
                # operates on the dict view; we just propagate the new score
                # by node_id and reorder.
                blended_by_id: dict[str, float] = {}
                for nd in (reranked.get("selected_nodes") or []):
                    nid = str(nd.get("node_id", ""))
                    if nid:
                        blended_by_id[nid] = float(nd.get("score", 0.0))
                if blended_by_id:
                    for n in search_result.selected_nodes:
                        if n.node_id in blended_by_id:
                            n.score = blended_by_id[n.node_id]
                    # Reorder by new score, drop nodes the reranker capped
                    # out (it limits to RERANK_TOP_K).
                    ordered_ids = [str(nd.get("node_id", ""))
                                   for nd in (reranked.get("selected_nodes") or [])]
                    rank: dict[str, int] = {nid: i for i, nid in enumerate(ordered_ids)}
                    kept = [n for n in search_result.selected_nodes if n.node_id in rank]
                    kept.sort(key=lambda n: rank.get(n.node_id, 1_000_000))
                    search_result.selected_nodes = kept
                if args.verbose:
                    stats = reranked.get("search_stats", {})
                    print(f"  [hybrid] reranked in "
                          f"{stats.get('hybrid_rerank_ms', '?')} ms "
                          f"(image_used={stats.get('hybrid_image_used', False)})")
            except Exception as exc:  # noqa: BLE001 — never break the query
                import warnings as _w  # noqa: PLC0415
                _w.warn(f"[query] hybrid rerank failed; falling back to "
                        f"PageIndex: {exc}")

    # ── Phase 5: page KPI snapshots ──
    # For every retrieved page that has a precomputed KPI summary, inject
    # a one-line snapshot. Cheap (O(1) dict lookup per page), useful for
    # all routes — gives the LLM structured numbers per page alongside the
    # prose evidence.
    if kpi_dir and not getattr(args, "no_kpi_snapshots", False):
        snaps = load_page_summaries(kpi_dir)
        if snaps:
            retrieved_pages: list[int] = []
            for node in search_result.selected_nodes:
                sp = int(getattr(node, "start_page", 0) or 0)
                ep = int(getattr(node, "end_page", sp) or sp)
                if sp > 0:
                    retrieved_pages.extend(range(sp, ep + 1))
            snap_block = format_page_snapshots_block(snaps, retrieved_pages)
            if snap_block:
                if args.verbose:
                    n_lines = snap_block.count("\nPage ")
                    print(f"  [kpi-snap] page snapshots for {n_lines} retrieved page(s)")
                prepended_evidence = (
                    prepended_evidence.rstrip() + "\n\n" + snap_block
                    if prepended_evidence else snap_block
                )

    # Multi-hop planner output (when --multi-hop fired and produced a plan).
    # Goes ABOVE all other prepended blocks so the LLM sees the reasoning
    # chain first, then KPI snapshots, then the assembled retrieval block.
    if plan_block:
        prepended_evidence = (
            plan_block.rstrip() + "\n\n" + prepended_evidence
            if prepended_evidence else plan_block
        )

    qa_timeout = args.qa_timeout if args.qa_timeout is not None else 120
    qa_engine = QAEngine(
        model=args.qa_model,
        timeout=qa_timeout,
        debug_evidence=args.debug_evidence,
    )

    # ── Block-level retrieval path (opt-in) ──────────────────────────────────
    # When --use-block-index-retrieval is on AND a built block_index is on
    # disk, retrieve blocks WITHIN the sections selected by tree_search and
    # answer from those. Structured tables / charts / multi-line cells pass
    # through to ContextAssembler without flattening. Falls back to the
    # page-level path on any failure (missing index, empty hit set, etc.)
    # so the flag is always safe to leave on.
    if getattr(args, "use_block_index_retrieval", False):
        blocks = _retrieve_blocks_for_search(
            search_result, pages_dir, intent_dict,
            top_k=getattr(args, "block_index_top_k", 30),
            verbose=args.verbose,
        )
        if blocks:
            if args.verbose:
                print(f"  [block_index] retrieved {len(blocks)} block(s) "
                      f"across {len({b.page for b in blocks})} page(s)")
            response = qa_engine.answer_from_blocks(
                blocks               = blocks,
                intent               = intent_dict,
                query                = search_result.query,
                stream               = args.stream,
                output_mode          = args.output_mode,
                print_chunks         = args.stream,
                budget_overrides     = budget_overrides,
                prepended_evidence   = prepended_evidence,
            )
            return search_result, response
        if args.verbose:
            print("  [block_index] no blocks retrieved — falling back to "
                  "page-level evidence path")

    response = qa_engine.answer_from_search_result(
        search_result=search_result.to_dict(),
        intent=intent_dict,
        stream=args.stream,
        output_mode=args.output_mode,
        pages_dir=pages_dir,
        tables_dir=tables_dir,
        images_dir=images_dir,
        print_chunks=args.stream,
        budget_overrides=budget_overrides,
        prepended_evidence=prepended_evidence,
    )
    return search_result, response


# ── Block-index retrieval helper ─────────────────────────────────────────────

def _retrieve_blocks_for_search(
    search_result,
    pages_dir: str,
    intent_dict: dict | None,
    top_k: int = 30,
    verbose: bool = False,
) -> list:
    """Load the block index for the document and filter by the sections
    that tree_search selected, plus an optional keyword search on the
    user's query.

    Returns an empty list when no block index exists, the load fails,
    or no blocks match — caller falls back to the page-level path.
    """
    import os  # noqa: PLC0415
    try:
        from block_index import BlockRetriever, BlockStore  # noqa: PLC0415
    except ImportError as exc:
        if verbose:
            print(f"  [block_index] not importable: {exc}")
        return []

    # Discover the on-disk block index. Two locations:
    #   - <pages_dir>/block_index/blocks.json   (corpus-mode pipeline)
    #   - block_index/output/blocks.json        (single-doc default)
    candidates = [
        os.path.join(pages_dir, "block_index"),
        "block_index/output",
    ]
    store = None
    for path in candidates:
        if os.path.isfile(os.path.join(path, "blocks.json")):
            store = BlockStore.load(path)
            if len(store) > 0:
                break
            store = None
    if store is None or len(store) == 0:
        if verbose:
            print(f"  [block_index] no blocks.json found in {candidates}")
        return []

    retriever = BlockRetriever(store)

    # 1. Section filter from tree_search selected_nodes.
    section_ids = [
        n.node_id for n in getattr(search_result, "selected_nodes", [])
        if getattr(n, "node_id", None)
    ]
    section_blocks = retriever.filter(
        section_ids=section_ids or None,
        exclude_headers_footers=True,
    ) if section_ids else []

    # 2. Direct keyword search across the whole doc (any section), so a
    # table that the section retriever missed but contains the query
    # terms still surfaces.
    query_str = getattr(search_result, "query", "") or (
        intent_dict.get("original_query", "") if intent_dict else ""
    )
    search_hits = retriever.search(
        query_str, top_k=top_k, min_confidence=0.0,
    ) if query_str else []

    # Merge unique by block_id, preferring the higher score.
    by_id: dict[str, object] = {}
    for b in section_blocks:
        by_id[b.block_id] = b
    for h in search_hits:
        # Search hits go on top — they're more relevant than the
        # blanket section dump.
        by_id[h.block.block_id] = h.block

    return list(by_id.values())[: top_k]


# ── KPI helper ────────────────────────────────────────────────────────────────

def _build_kpi_block(
    kpi_dir: str,
    intent_keywords: list[str],
    intent_dict: dict,
    query: str,
    verbose: bool,
) -> str:
    """Load all_kpis.json, score by keywords, return a prompt-ready block.

    For comparison/trend queries, also invokes the Phase 3 reasoner to
    pre-compute pct change and CAGR over multi-year matches and appends
    those as a "VERIFIED CALCULATIONS" block.

    Returns "" when the KPI file is missing, no row matches, or the dir is
    empty — the caller falls through to plain tree+page-scanner retrieval.
    """
    kpis = load_kpis(kpi_dir)
    if not kpis:
        if verbose:
            print(f"  [kpi] no KPIs at {kpi_dir}/json/all_kpis.json — falling through")
        return ""

    # Year hint: any 4-digit year in the keywords or entities.years list.
    year: str | None = None
    for kw in intent_keywords:
        kw_str = str(kw)
        if len(kw_str) == 4 and kw_str.isdigit() and kw_str.startswith(("19", "20")):
            year = kw_str
            break
    if year is None:
        for y in (intent_dict.get("entities") or {}).get("years") or []:
            ys = str(y)
            if len(ys) == 4 and ys.isdigit():
                year = ys
                break

    matches = search_kpis(kpis, intent_keywords, year=year, top_k=12)
    if not matches:
        if verbose:
            print(f"  [kpi] {len(kpis)} KPIs loaded, 0 matched keywords {intent_keywords}")
        return ""
    if verbose:
        print(f"  [kpi] {len(matches)}/{len(kpis)} KPI rows matched "
              f"(year={year or 'any'}); prepending to evidence")

    block = format_kpi_block(matches)

    # ── Phase 3: numeric reasoning ──
    # Run when the query phrasing asks for it (compare/trend/yoy/cagr/...)
    # OR when retrieval pulled multi-year data without an explicit year filter
    # — in the latter case the user almost always wants to see a delta.
    wants = query_wants_reasoning(query)
    distinct_years = {str(m.get("year") or "") for m in matches if m.get("year")}
    if wants or len(distinct_years) >= 2:
        facts = compute_facts(matches)
        facts_block = format_computed_facts(facts)
        if facts_block:
            if verbose:
                print(f"  [kpi] computed {len(facts)} verified calculation(s)")
            block = (block + "\n\n" + facts_block) if block else facts_block

    return block


# ── Phase 4: cross-document KPI comparison ──────────────────────────────────

def _build_cross_doc_kpi_block(
    selected_docs,                  # list[Document] from lib.corpus
    intent_keywords: list[str],
    intent_dict: dict,
    query: str,
    verbose: bool,
) -> tuple[str, list[str]]:
    """Aggregate KPIs across selected docs into a side-by-side block.

    Returns ``(block_text, doc_ids_with_matches)``. Empty block when no doc
    has KPIs matching the query — caller should fall back to the per-doc
    loop.
    """
    # Year hint (same logic as single-doc).
    year: str | None = None
    for kw in intent_keywords:
        kw_str = str(kw)
        if len(kw_str) == 4 and kw_str.isdigit() and kw_str.startswith(("19", "20")):
            year = kw_str
            break
    if year is None:
        for y in (intent_dict.get("entities") or {}).get("years") or []:
            ys = str(y)
            if len(ys) == 4 and ys.isdigit():
                year = ys
                break

    per_doc_matches: dict[str, list[dict]] = {}
    for d in selected_docs:
        kpis = load_kpis(d.paths.kpi_dir)
        if not kpis:
            continue
        matches = search_kpis(kpis, intent_keywords, year=year, top_k=8)
        if matches:
            per_doc_matches[d.doc_id] = matches

    if not per_doc_matches:
        if verbose:
            print(f"  [kpi-x] no doc had KPI matches for keywords {intent_keywords}")
        return "", []

    block = format_multi_doc_kpi_block(per_doc_matches)
    facts = compute_multi_doc_facts(per_doc_matches)
    facts_block = format_multi_doc_facts(facts)
    if facts_block:
        block = block + "\n\n" + facts_block
    if verbose:
        print(f"  [kpi-x] cross-doc KPI block: {len(per_doc_matches)} doc(s), "
              f"{len(facts)} cross-doc calculation(s)")
    return block, list(per_doc_matches.keys())


def _answer_cross_doc(
    args: argparse.Namespace,
    intent_dict: dict,
    cross_doc_block: str,
    contributing_doc_ids: list[str],
    budget_overrides: dict | None,
):
    """Run a single QA call with the cross-doc KPI block as the only evidence.

    Skips per-doc tree search entirely — for cross-doc comparison the LLM
    already has the side-by-side facts it needs in the prepended block.
    Supporting prose evidence per doc is omitted to keep the prompt small
    (essential on slow CPU + small models).
    """
    qa_timeout = args.qa_timeout if args.qa_timeout is not None else 120
    synthetic_search = {
        "query": args.query,
        "selected_nodes": [],
        "confidence": 1.0,
    }
    response = QAEngine(
        model=args.qa_model,
        timeout=qa_timeout,
        debug_evidence=args.debug_evidence,
    ).answer_from_search_result(
        search_result=synthetic_search,
        intent=intent_dict,
        stream=args.stream,
        output_mode=args.output_mode,
        pages_dir=None,
        tables_dir=None,
        images_dir=None,
        print_chunks=args.stream,
        budget_overrides=budget_overrides,
        prepended_evidence=cross_doc_block,
    )
    return response


# ── Main ─────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="query",
        description="Ask a question over an indexed PDF (single-doc) or "
                    "across an indexed corpus of PDFs (multi-doc).",
    )
    ap.add_argument("--query", required=True, help="Natural language question.")

    # ── Multi-doc mode ──
    ap.add_argument("--corpus-dir", default=None,
                    help="Multi-doc mode. Path to a corpus directory built by "
                         "`run_pipeline.py --corpus-dir <dir>`. Overrides the "
                         "single-doc paths below.")
    ap.add_argument("--top-docs", type=int, default=3,
                    help="In multi-doc mode, query the top-K most-relevant docs "
                         "(default: 3).")

    # ── Single-doc mode (legacy) ──
    ap.add_argument("--tree", default="tree_index/output/tree_index.json",
                    help="Path to tree_index.json (single-doc mode).")
    ap.add_argument("--pages-dir", default="output",
                    help="pdf_parser output dir (single-doc mode).")
    ap.add_argument("--images-dir", default="vision_engine/output",
                    help="vision_engine output dir (single-doc mode).")
    ap.add_argument("--tables-dir", default="table_engine/output",
                    help="table_engine output dir (single-doc mode).")
    ap.add_argument("--kpi-dir", default="kpi_engine/output",
                    help="kpi_engine output dir (single-doc mode). Used by "
                         "the KPI route to prepend matching KPI rows to "
                         "evidence. Empty / missing = fall through to "
                         "regular retrieval.")
    ap.add_argument("--no-kpi-snapshots", action="store_true",
                    help="Skip injecting per-page KPI summary snapshots "
                         "alongside retrieved evidence.")

    ap.add_argument("--model", default="qwen2.5:3b",
                    help="Ollama model for routing — intent parsing + tree "
                         "reasoning (default: qwen2.5:3b — small, fast, "
                         "sufficient for navigation). The final grounded "
                         "answer uses --qa-model instead.")
    ap.add_argument("--qa-model", default="qwen3:8b",
                    help="Ollama model used by qa_engine for the final "
                         "grounded answer (default: qwen3:8b — heavier, "
                         "more capable). Routing (--model) handles intent "
                         "parsing and tree navigation cheaply; this model "
                         "only generates the final answer.")
    ap.add_argument("--tree-timeout", type=int, default=45,
                    help="Seconds to wait for each LLM tree-reasoning call (default: 45). "
                         "Pairs with the keep_alive=30m + warmup pair in lib/ollama_client.py; "
                         "warm qwen2.5:3b returns in 2-5s so 45s is very generous. Bump to 90 if "
                         "you run on CPU and routinely hit cold-start timeouts.")
    ap.add_argument("--qa-timeout", type=int, default=None,
                    help="Seconds to wait for the QA generation call (default: 120). "
                         "phi3 typically needs --qa-timeout 240 on a CPU; "
                         "raise to 300+ on a cold start.")
    ap.add_argument("--no-intent-llm", action="store_true",
                    help="Skip the LLM intent-parsing call; use rule-based extraction "
                         "only. Saves up to ~25 s on slow CPUs.")
    ap.add_argument("--debug-evidence", action="store_true",
                    help="Print the evidence block sent to the QA model. Use this "
                         "when the answer comes back as 'Not found in document.' "
                         "to verify the right page made it into the prompt.")
    ap.add_argument("--use-block-index-retrieval", action="store_true",
                    help="Use block_index for the QA evidence path. Loads "
                         "<pages_dir>/block_index/blocks.json (built earlier "
                         "via run_pipeline.py --use-block-index) and retrieves "
                         "blocks WITHIN the sections selected by tree_search. "
                         "Preserves structured tables / charts / multi-line "
                         "cells; never flattens OCR text. Falls back to the "
                         "page-level enrichment path when no block index is "
                         "present.")
    ap.add_argument("--block-index-top-k", type=int, default=30,
                    help="Max blocks fetched per query when "
                         "--use-block-index-retrieval is set. The "
                         "ContextAssembler still applies the per-type token "
                         "budget afterwards.")
    ap.add_argument("--max-context-tokens", type=int, default=None,
                    help="Override the per-call evidence-block token budget. "
                         "Defaults from qa_engine/config.py: 2500 for "
                         "3B-or-smaller models, 4500 for 7B+. Lower values "
                         "force the assembler to surface fewer, more relevant "
                         "items; higher values relax the cap when answers "
                         "feel under-evidenced.")
    ap.add_argument("--hybrid", action="store_true",
                    help="Enable semantic re-ranker on top of PageIndex tree "
                         "search. Requires `pip install -r "
                         "hybrid_retrieval/requirements.txt`. PageIndex stays "
                         "primary; embeddings (BGE-M3 + CLIP) are a secondary "
                         "tie-breaker. First query for a doc pays a one-time "
                         "embedding cost (~3 min on 200 pages, CPU); cached "
                         "thereafter for the process lifetime.")
    ap.add_argument("--semantic-weight", type=float, default=0.40,
                    help="With --hybrid: how much the semantic score "
                         "displaces the PageIndex score. 0.0 = no rerank, "
                         "1.0 = pure semantic. Default 0.4.")
    ap.add_argument("--prebuild-embeddings", action="store_true",
                    help="With --hybrid: build the embedding index "
                         "eagerly at startup (before answering the query) "
                         "so the first answer isn't slowed by encoding.")
    ap.add_argument("--no-relationships", action="store_true",
                    help="Skip cross-page relationship expansion. By "
                         "default, queries flagged as comparison or "
                         "multi-entity widen their candidate pool by "
                         "following output/relationships.json (built at "
                         "indexing time). Use this flag to force pure "
                         "tree-search retrieval.")
    ap.add_argument("--multi-hop", action="store_true",
                    help="Decompose complex queries into sub-questions "
                         "before retrieval (one extra LLM call). Adds "
                         "~5-7s to query time. The planner's plan + "
                         "intermediate findings are prepended to evidence "
                         "so the final QA model sees the reasoning chain. "
                         "KPI fast-path queries skip the planner.")
    ap.add_argument("--multi-hop-model", default=None,
                    help="With --multi-hop: override the planner model. "
                         "Defaults to --model (the routing tier).")
    ap.add_argument("--output-mode", default="text", choices=("text", "json", "auto"),
                    help="QA response format (text = human; json = structured).")
    ap.add_argument("--stream", action="store_true",
                    help="Stream the answer to stdout as it is generated.")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--ollama-host", default="http://localhost:11434",
                    help="Ollama URL (default: http://localhost:11434).")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="Skip the Ollama-up check at startup. Only safe if "
                         "the metadata fast-path is the entire intended flow.")
    args = ap.parse_args(argv)

    # Pass --max-context-tokens through as an env var so qa_engine.config's
    # context_budget_for() picks it up without extra plumbing through every
    # call site (assembler, retry path, etc.).
    if args.max_context_tokens is not None:
        import os as _os
        _os.environ["MAX_CONTEXT_TOKENS"] = str(int(args.max_context_tokens))

    # Eagerly build the hybrid embedding index so the first query doesn't pay
    # the one-time encoding cost. Only fires when both --hybrid and
    # --prebuild-embeddings were passed AND the deps are installed.
    if getattr(args, "hybrid", False) and getattr(args, "prebuild_embeddings", False):
        try:
            from hybrid_retrieval import HYBRID_AVAILABLE  # noqa: PLC0415
            if HYBRID_AVAILABLE:
                from hybrid_retrieval import get_doc_cache  # noqa: PLC0415
                import os as _os  # noqa: PLC0415
                doc_id = _os.path.basename(_os.path.normpath(args.pages_dir)) or "doc"
                if args.verbose:
                    print(f"[hybrid] prebuilding embeddings for {doc_id!r} ...")
                get_doc_cache().get_or_build(
                    doc_id=doc_id,
                    pages_dir=args.pages_dir,
                    tables_dir=args.tables_dir,
                    images_dir=args.images_dir,
                    verbose=args.verbose,
                )
        except Exception as exc:  # noqa: BLE001 — never block the actual query
            print(f"[hybrid] prebuild failed: {exc}", file=sys.stderr)

    # ── 0a. Pre-flight: Ollama up + model pulled ──
    # Without this, queries silently degrade to scorer-only retrieval and
    # return "Not found in document." with confidence 0.00 when Ollama is
    # down — wasting the user's time on a 30-second run that was always
    # going to fail.
    if not args.skip_preflight:
        from lib.preflight import preflight_check
        ready, msg = preflight_check(args.ollama_host, [args.model])
        if not ready:
            print(msg, file=sys.stderr)
            return 1
        if msg and args.verbose:
            print(msg)

    # ── 0. Metadata fast path ──
    if looks_like_metadata_query(args.query):
        if args.verbose:
            print("\n[0] Metadata fast-path lookup ...")
        hit = None
        hit_doc_id: str | None = None
        if args.corpus_dir:
            hit, hit_doc_id = lookup_in_corpus(args.query, args.corpus_dir)
        else:
            hit = metadata_lookup(args.query, pages_dir=args.pages_dir)
        if hit is not None:
            print(f"\nFinal Answer:\n* {hit.field}: {hit.value}")
            if hit_doc_id:
                print(f"Source: {hit_doc_id} / Page {hit.page_number}")
            else:
                print(f"Source: Page {hit.page_number}")
            print(f"Confidence: {hit.confidence:.2f}")
            return 0
        elif args.verbose:
            print("  (no field match; falling through to tree search)")

    # ── 0b. KPI fast-path ──
    # Numeric financial questions ("What was EBITDA in FY23?") that name
    # a known KPI alias bypass tree search entirely — the KPI engine has
    # already extracted exact rows with confidence scores. ~10ms latency,
    # exact by construction. Falls through to tree search when no row
    # matches the query.
    if not args.corpus_dir and looks_like_kpi_query(args.query):
        if args.verbose:
            print("\n[0b] KPI fast-path lookup ...")
        kpi_hit = kpi_lookup(args.query, kpis_dir="kpi_engine/output")
        if kpi_hit is not None:
            value_str = kpi_hit.value_raw or (str(kpi_hit.value) if kpi_hit.value is not None else "")
            year_str = f" ({kpi_hit.year})" if kpi_hit.year else ""
            unit_str = f" {kpi_hit.unit}" if kpi_hit.unit else ""
            print(f"\nFinal Answer:\n* {kpi_hit.kpi_name}{year_str}: {value_str}{unit_str}")
            print(f"Source: Page {kpi_hit.page} ({kpi_hit.source_type.title()})")
            print(f"Confidence: {kpi_hit.confidence:.2f}")
            return 0
        elif args.verbose:
            print("  (no KPI match; falling through to tree search)")

    # ── 1. Understand the query ──
    if args.verbose:
        mode = "rule-based, LLM skipped" if args.no_intent_llm else f"LLM={args.model}"
        print(f"\n[1] Analysing query ({mode}) ...")
    t0 = time.perf_counter()
    intent_obj = QueryEngine(
        model=args.model, use_llm=not args.no_intent_llm,
    ).analyze(args.query)
    intent_dict = intent_obj.to_dict()
    intent_keywords = list(intent_obj.keywords)
    if args.verbose:
        print(f"  intent={intent_obj.intent!r}  keywords={intent_keywords}  "
              f"entities={intent_obj.entities}")
        print(f"  elapsed={time.perf_counter() - t0:.2f}s")

    # ── 1b. Route query → optional QA budget overrides ──
    decision = route_query(args.query, intent=intent_dict)
    budget_overrides = decision.budget_overrides
    if args.verbose:
        print(f"  router: {describe_route(decision)}")

    # ── 1c. KPI route → load + prepend KPI rows + computed facts ──
    kpi_block = ""
    if decision.route == ROUTE_KPI:
        kpi_block = _build_kpi_block(
            kpi_dir=args.kpi_dir,
            intent_keywords=intent_keywords,
            intent_dict=intent_dict,
            query=args.query,
            verbose=args.verbose,
        )

    # ── Single-doc legacy path ──
    if not args.corpus_dir:
        if args.verbose:
            print(f"\n[2/3] Searching tree + answering: {args.tree}")
        t0 = time.perf_counter()
        _, response = _query_one_document(
            args, intent_dict, intent_keywords,
            pages_dir=args.pages_dir,
            tree_path=args.tree,
            tables_dir=args.tables_dir,
            images_dir=args.images_dir,
            budget_overrides=budget_overrides,
            prepended_evidence=kpi_block,
            kpi_dir=args.kpi_dir,
        )
        if args.verbose:
            print(f"  elapsed={time.perf_counter() - t0:.2f}s")
        if not args.stream:
            _print_answer(response.answer, response.sources, response.confidence)
        else:
            _print_answer("", response.sources, response.confidence)
        return 0

    # ── Multi-doc path ──
    corpus = load_corpus(args.corpus_dir)
    if not corpus.documents:
        print(f"[ERROR] No documents found in corpus '{args.corpus_dir}'. "
              f"Run `python run_pipeline.py --corpus-dir {args.corpus_dir} "
              f"--pdf_path your.pdf` first.", file=sys.stderr)
        return 1

    selected = select_documents(args.query, corpus, top_k=args.top_docs)
    if args.verbose:
        print(f"\n[2] Document selection ({len(selected)}/{len(corpus)} docs):")
        for d in selected:
            print(f"   - {d.doc_id}  ({d.total_pages} pages)  '{d.title[:60]}'")

    # ── Phase 4: cross-document KPI comparison ──
    # When the query asks for a cross-doc compare AND the route is KPI AND
    # at least 2 docs were selected, we aggregate KPIs from each doc into a
    # side-by-side block and run ONE QA call. The per-doc loop below is
    # skipped in that case; if the cross-doc block ends up empty (no doc had
    # matching KPIs), we fall through.
    if (decision.route == ROUTE_KPI
            and len(selected) >= 2
            and query_wants_cross_doc(args.query)):
        if args.verbose:
            print(f"\n[2b] Cross-document KPI comparison across {len(selected)} doc(s) ...")
        xblock, contributing = _build_cross_doc_kpi_block(
            selected_docs=selected,
            intent_keywords=intent_keywords,
            intent_dict=intent_dict,
            query=args.query,
            verbose=args.verbose,
        )
        if xblock:
            t0 = time.perf_counter()
            response = _answer_cross_doc(
                args=args,
                intent_dict=intent_dict,
                cross_doc_block=xblock,
                contributing_doc_ids=contributing,
                budget_overrides=budget_overrides,
            )
            if args.verbose:
                print(f"  elapsed={time.perf_counter() - t0:.2f}s")
            tag = f"cross-doc: {', '.join(contributing)}"
            if not args.stream:
                _print_answer(response.answer, response.sources,
                              response.confidence, doc_id=tag)
            else:
                _print_answer("", response.sources,
                              response.confidence, doc_id=tag)
            return 0
        # else fall through to per-doc loop

    # Run retrieval against each selected doc IN PARALLEL; pick the
    # highest-confidence answer. Each worker runs the full per-doc
    # pipeline (KPI block build → tree search → page scanner → QA) and
    # returns (confidence, doc_id, response) or None on failure.
    def _query_doc(d) -> tuple[float, str, object] | None:
        try:
            per_doc_kpi_block = ""
            if decision.route == ROUTE_KPI:
                per_doc_kpi_block = _build_kpi_block(
                    kpi_dir=d.paths.kpi_dir,
                    intent_keywords=intent_keywords,
                    intent_dict=intent_dict,
                    query=args.query,
                    verbose=args.verbose,
                )
            _, response = _query_one_document(
                args, intent_dict, intent_keywords,
                pages_dir=d.paths.pages_dir,
                tree_path=d.paths.tree_path,
                tables_dir=d.paths.tables_dir,
                images_dir=d.paths.images_dir,
                budget_overrides=budget_overrides,
                prepended_evidence=per_doc_kpi_block,
                kpi_dir=d.paths.kpi_dir,
            )
            return (response.confidence, d.doc_id, response)
        except Exception as exc:
            print(f"[WARN] querying {d.doc_id!r} failed: {exc}", file=sys.stderr)
            return None

    if args.verbose:
        print(f"\n[3] Querying {len(selected)} doc(s) in parallel "
              f"(workers={CORPUS_QUERY_WORKERS}) ...")

    best: tuple[float, str, object] | None = None
    # max_workers caps at len(selected) to avoid spawning idle threads
    # when the user picked top_docs=1 or similar.
    workers = max(1, min(CORPUS_QUERY_WORKERS, len(selected)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_query_doc, selected):
            if result is None:
                continue
            if best is None or result[0] > best[0]:
                best = result

    if best is None:
        print("\nFinal Answer: Not found in document.")
        print("Source: (none)")
        print("Confidence: 0.00")
        return 0

    _, doc_id, response = best
    if not args.stream:
        _print_answer(response.answer, response.sources, response.confidence, doc_id=doc_id)
    else:
        _print_answer("", response.sources, response.confidence, doc_id=doc_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
