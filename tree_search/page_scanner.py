"""
Page-level keyword scanner — deterministic retrieval fallback for tree search.

Why this exists
───────────────
``TreeSearcher`` ranks nodes by title and summary match. When the answer
to a query lives inside a section (a bullet point, a paragraph) but isn't
named in the section title, no node scores high and the score-based
fallback can pick an unrelated page.

This scanner walks every per-page JSON, scores each page by keyword
density, and returns the top-K matches. It runs in <1 s for a 200-page
PDF and uses **no LLM calls** — purely deterministic.

The scanner is designed to be *complementary* to tree search, not a
replacement: ``augment_with_keyword_pages`` merges its top hits into a
``SearchResult`` as synthetic single-page nodes so the rest of the QA
pipeline consumes them unchanged.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Iterable

from lib.finance_aliases import ALIASES as _FINANCE_ALIASES
from tree_index.utils.loader import load_page_texts
from tree_search.models.search_node import SearchNode
from tree_search.models.search_result import SearchResult


# Words too generic to be useful as keywords; ignored if they slip through.
_LOW_VALUE_WORDS: set[str] = {
    "the", "and", "for", "with", "from", "this", "that", "have", "been",
    "year", "report", "company", "business", "section", "page", "data",
    "information", "details", "give",
}

# Domain synonyms now live in ``lib/finance_aliases.py`` as a SYMMETRIC
# closure: ``{eps: [earnings per share]}`` AND ``{earnings per share: [eps]}``.
# Before this consolidation the local map was one-directional, so a query
# of "net income" never expanded to "pat" even though they're the same.

def _expand_with_synonyms(keywords: list[str]) -> list[str]:
    """Return ``keywords`` plus every alias from the SSOT alias map.

    Matching is bi-directional: a query keyword ``"net income"`` expands
    to ``"pat", "profit after tax", "net profit", "profit for the year"``
    AND a query keyword ``"pat"`` expands the same set.

    Lookup tries:
      (a) the whole keyword (``"fair value"``);
      (b) each whitespace-split token of the keyword (``"fair"``, ``"value"``);
      (c) substring presence in the joined keyword text (legacy behaviour
          for multi-word triggers like ``"cash flow"``).
    Duplicates are removed while preserving order; ``keywords`` come first.
    """
    out: list[str] = list(keywords)
    seen: set[str] = {k.lower() for k in keywords}

    def _add(term: str) -> None:
        t = term.lower()
        if t and t not in seen:
            seen.add(t)
            out.append(term)

    joined = " ".join(k.lower() for k in keywords)

    for kw in keywords:
        kw_l = kw.lower().strip()
        if not kw_l:
            continue
        # (a) full-keyword direct hit
        for syn in _FINANCE_ALIASES.get(kw_l, ()):
            _add(syn)
        # (b) per-token expansion (catches multi-word keywords like "fair value
        # hedge" -> the "hedge" sub-token expands hedge group)
        for tok in kw_l.split():
            for syn in _FINANCE_ALIASES.get(tok, ()):
                _add(syn)

    # (c) substring trigger — covers the legacy case where a multi-word
    # alias key (e.g. "cash flow") wasn't a discrete keyword but appears
    # inside a longer phrase the user typed.
    for trigger, syns in _FINANCE_ALIASES.items():
        if " " in trigger and trigger in joined:
            for syn in syns:
                _add(syn)

    return out


def _tokenize_text(text: str) -> str:
    """Lowercase and collapse whitespace for case-insensitive matching."""
    return re.sub(r"\s+", " ", text.lower())


def _load_page_headings(pages_path: str) -> dict[int, list[str]]:
    """Load the ``headings`` list per page from pdf_parser JSON output.

    Mirrors the file-discovery logic used by ``load_page_texts`` so the
    heading bonus runs against the same corpus the keyword scorer scans.
    Each heading dict is reduced to its display text. Failures are silent —
    missing headings just disable the bonus for that page.
    """
    candidates = [
        pages_path,
        f"{pages_path.rstrip('/')}/json",
        f"{pages_path.rstrip('/')}/json/all_pages.json",
    ]
    pages_data: list[dict] | None = None
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as fh:
                    pages_data = json.load(fh)
            else:
                files = sorted(glob.glob(os.path.join(path, "page_*.json")))
                if not files:
                    continue
                pages_data = []
                for fp in files:
                    with open(fp, encoding="utf-8") as fh:
                        pages_data.append(json.load(fh))
            if pages_data:
                break
        except (OSError, json.JSONDecodeError):
            continue

    if not pages_data:
        return {}

    out: dict[int, list[str]] = {}
    for page in pages_data:
        page_num = page.get("page_number")
        if page_num is None:
            continue
        headings_raw = page.get("headings", []) or []
        # Headings may be plain strings or dicts with a ``text`` field.
        texts: list[str] = []
        for h in headings_raw:
            if isinstance(h, str):
                if h.strip():
                    texts.append(h.strip())
            elif isinstance(h, dict):
                t = h.get("text") or h.get("title") or ""
                if t.strip():
                    texts.append(t.strip())
        if texts:
            out[int(page_num)] = texts
    return out


def _normalize_for_phrase_match(text: str) -> str:
    """Lowercase + collapse all runs of non-alphanumeric chars to single spaces.

    Phrases like ``"provisions, contingent liabilities"`` and ``"provisions
    contingent liabilities"`` must match — the former is how the document
    actually writes it; the latter is what our n-gram extractor produces.
    """
    return re.sub(r"[^a-z0-9\-]+", " ", text.lower()).strip()


def _phrase_score(text_lower: str, query: str | None) -> float:
    """Bonus when the user's query (or fragments of it) appears verbatim.

    Counters the failure mode where balance-sheet tables with high raw
    keyword counts ("liabilities", "provisions") outrank policy paragraphs
    that contain the actual concept ("provisions, contingent liabilities
    and contingent assets") in coherent prose.

    - Stop-words are stripped before forming n-grams.
    - Punctuation in both the query and page text is normalised to spaces
      so comma-separated lists in the document still match.
    - Hyphenated tokens (``covid-19``) are kept whole.
    """
    if not query or not text_lower:
        return 0.0
    q = query.lower().strip()
    if not q:
        return 0.0

    # Normalise both sides — punctuation collapses to spaces.
    text_norm = _normalize_for_phrase_match(text_lower)

    # Tokenize keeping hyphenated words whole; drop stop-words and short tokens.
    words_all = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", q)
    words = [w for w in words_all if w not in _LOW_VALUE_WORDS and len(w) >= 3]

    # Whole-query exact match (against the normalised text). Requires at
    # least one substantive word so a query of pure stop-words can't qualify.
    score = 0.0
    q_norm = _normalize_for_phrase_match(q)
    if words and len(q_norm) >= 8 and q_norm in text_norm:
        score += 5.0

    if len(words) < 2:
        return score

    # 3-grams of substantive words.
    for i in range(len(words) - 2):
        tri = " ".join(words[i:i + 3])
        if len(tri) >= 10 and tri in text_norm:
            score += 2.0

    # Bigrams of substantive words.
    for i in range(len(words) - 1):
        bi = " ".join(words[i:i + 2])
        if len(bi) >= 8 and bi in text_norm:
            score += 0.7

    return score


def _heading_bonus(
    headings_lower: list[str],
    keywords: list[str],
    query: str | None,
) -> float:
    """Bonus when query phrasing or keywords appear in any page heading.

    Page headings are the strongest possible signal that a page is "about"
    a given topic — a heading "Contract assets" on the definition page beats
    50 mentions of "contract" on a revenue table. Without this term, the
    keyword-density formula systematically demotes definition / policy
    pages that have one clearly-titled section over busy numeric pages
    where the keyword shows up incidentally.

    Returns a value capped at 1.4 so it stays on the same scale as the
    existing keyword_term + phrase_term sum (~0.3 each on a strong page).
    """
    if not headings_lower:
        return 0.0
    haystack = "\n".join(headings_lower)
    if not haystack.strip():
        return 0.0

    bonus = 0.0
    if query:
        q = query.lower().strip()
        q_norm = _normalize_for_phrase_match(q)
        haystack_norm = _normalize_for_phrase_match(haystack)
        if q_norm and len(q_norm) >= 6 and q_norm in haystack_norm:
            bonus += 1.0  # full query phrase in a heading — strongest signal

    if keywords:
        substantive = [
            k.lower() for k in keywords
            if k and k.lower() not in _LOW_VALUE_WORDS and len(k) >= 3
        ]
        if substantive:
            matched = sum(1 for k in substantive if k in haystack)
            bonus += 0.4 * (matched / len(substantive))

    return min(bonus, 1.4)


def _score_page(
    text_lower: str,
    keywords: list[str],
    query: str | None = None,
    headings: list[str] | None = None,
) -> tuple[float, int]:
    """Return (density_score, total_hit_count) for a page.

    Density = total hits / log(page length) — favours short pages with a
    real concentration of hits over long pages with passing mentions. When
    ``query`` is provided, an additive phrase-match bonus rewards pages
    where the user's query phrasing appears verbatim. When ``headings`` is
    provided, an additional heading-match bonus surfaces pages whose
    section titles align with the query (the strongest "page is about X"
    signal we have).
    """
    if not text_lower or not keywords:
        return 0.0, 0
    total_hits = 0
    distinct_kw_hit = 0
    for kw in keywords:
        if not kw:
            continue
        kw_l = kw.lower()
        if kw_l in _LOW_VALUE_WORDS:
            continue
        # Word-boundary match for short keywords; substring for long/hyphenated
        # ones (so "covid-19" matches "COVID-19" exactly, and "covid" still
        # substring-matches "COVID-19" when the entity extractor stripped it).
        if len(kw_l) >= 6 or "-" in kw_l or any(c.isdigit() for c in kw_l):
            count = text_lower.count(kw_l)
        else:
            count = len(re.findall(rf"\b{re.escape(kw_l)}\b", text_lower))
        if count > 0:
            distinct_kw_hit += 1
            total_hits += count

    phrase_bonus = _phrase_score(text_lower, query)
    headings_lower = [h.lower() for h in (headings or []) if h]
    heading_term = _heading_bonus(headings_lower, keywords, query)

    if total_hits == 0 and phrase_bonus == 0.0 and heading_term == 0.0:
        return 0.0, 0

    # Normalise so a 200-char page with 3 hits beats a 5000-char page with 4.
    page_chars = max(len(text_lower), 200)
    # Bonus: rewarding pages where multiple distinct keywords co-occur.
    coverage_bonus = 1.0 + 0.5 * max(distinct_kw_hit - 1, 0)
    # Sub-linear hit term so a page with 27 hits scores meaningfully higher
    # than a page with 3, but isn't dominated entirely by raw frequency.
    keyword_term = ((total_hits ** 0.7) / (page_chars ** 0.5)) * coverage_bonus
    # Phrase bonus is an *absolute* signal — a verbatim n-gram match is
    # equally meaningful on a short paragraph or a long policy section,
    # so we don't divide by page length here. The 0.20 scaling places one
    # 3-gram hit (+2.0 raw) at ~0.40, which dominates a typical
    # keyword_term of ~0.3 from a noisy table page.
    phrase_term = phrase_bonus * 0.20

    raw = keyword_term + phrase_term + heading_term
    # Don't cap — page_scanner.py used to clamp to 1.0, but that caused two
    # pages with very different hit counts (e.g. 51 vs 35) to tie at 1.0,
    # falling back to insertion order. The downstream evidence ranker sorts
    # by score, so we need the raw signal to differentiate. The
    # search_result.confidence field is clamped at the assignment site
    # instead (see augment_with_keyword_pages).
    return raw * 2.0, total_hits


def _snippet_around_first_hit(text: str, keywords: Iterable[str], window: int = 120) -> str:
    """Return ±window chars around the first keyword hit (for human display)."""
    text_l = text.lower()
    for kw in keywords:
        if not kw:
            continue
        idx = text_l.find(kw.lower())
        if idx >= 0:
            start = max(0, idx - window)
            end   = min(len(text), idx + len(kw) + window)
            snippet = text[start:end].strip()
            return ("..." if start > 0 else "") + snippet + ("..." if end < len(text) else "")
    return text[:200].strip()


def scan_pages_for_keywords(
    pages_dir: str,
    keywords: list[str],
    top_k: int = 5,
    min_score: float = 0.05,
    query: str | None = None,
) -> list[dict]:
    """Score every page by keyword density. Return top-K matching pages.

    Args:
        pages_dir:  Directory where pdf_parser writes ``json/page_NNN.json``
                    (or path to ``all_pages.json`` directly).
        keywords:   The query's keywords (from ``QueryEngine.analyze().keywords``).
        top_k:      Maximum number of pages to return.
        min_score:  Pages below this density score are discarded.
        query:      Original natural-language query. When provided, pages
                    where the query phrasing (or 2-3 word fragments of it)
                    appears verbatim get a strong bonus — this surfaces
                    policy paragraphs over keyword-noisy tables.

    Returns:
        ``[{page_number, score, hits, snippet, text}, ...]`` sorted by score desc.
        Empty list if no pages match.
    """
    if not keywords and not query:
        return []

    # Expand keywords with domain synonyms — keeps recall high when the
    # document phrases the same concept differently than the user.
    keywords = _expand_with_synonyms(list(keywords))

    # Reuse tree_index loader. It accepts either a file or a directory.
    candidates = [
        pages_dir,
        f"{pages_dir.rstrip('/')}/json",
        f"{pages_dir.rstrip('/')}/json/all_pages.json",
    ]
    page_texts: dict[int, str] = {}
    for path in candidates:
        page_texts = load_page_texts(path)
        if page_texts:
            break

    if not page_texts:
        return []

    page_headings = _load_page_headings(pages_dir)

    scored: list[dict] = []
    for page_num, text in page_texts.items():
        text_l = _tokenize_text(text)
        score, hits = _score_page(
            text_l, keywords, query=query,
            headings=page_headings.get(page_num),
        )
        if score >= min_score:
            scored.append({
                "page_number": page_num,
                "score":       round(score, 4),
                "hits":        hits,
                "snippet":     _snippet_around_first_hit(text, keywords),
                "text":        text,
            })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def _build_synthetic_node(hit: dict, rank: int) -> SearchNode:
    """Wrap a scanner hit as a ``SearchNode`` so the QA pipeline accepts it."""
    page_num = int(hit["page_number"])
    title = f"Page {page_num} (keyword match)"
    return SearchNode(
        node_id=f"kw_{rank:03d}_p{page_num:03d}",
        title=title,
        summary=hit.get("snippet", "")[:500],
        level="keyword",
        start_page=page_num,
        end_page=page_num,
        score=float(hit["score"]),
        score_breakdown={"keyword_density": float(hit["score"])},
        metadata={"source": "page_scanner", "hits": int(hit.get("hits", 0))},
    )


def augment_with_keyword_pages(
    search_result: SearchResult,
    pages_dir: str,
    keywords: list[str],
    top_k: int = 5,
    force: bool = True,
    verbose: bool = False,
    query: str | None = None,
) -> SearchResult:
    """Merge keyword-scanner top hits into ``search_result.selected_nodes``.

    Args:
        search_result: Output of ``TreeSearcher.search()``.
        pages_dir:     pdf_parser output dir holding ``json/page_NNN.json``.
        keywords:      Query keywords (from intent.keywords).
        top_k:         Max scanner pages to append.
        force:         If False, only run when tree confidence < 0.5.
        verbose:       Print scanner findings.
        query:         Original natural-language query — enables phrase-match
                       scoring so policy paragraphs outrank tabular pages
                       that just have many copies of the keywords.

    Returns:
        The (mutated) ``search_result``. Confidence is bumped to
        ``max(tree_confidence, top_scanner_score)``.
    """
    if not force and search_result.confidence >= 0.5:
        if verbose:
            print(f"[page_scanner] tree confidence {search_result.confidence:.2f} "
                  f">= 0.5 — skipping keyword fallback")
        return search_result

    hits = scan_pages_for_keywords(pages_dir, keywords, top_k=top_k, query=query)
    if not hits:
        if verbose:
            print("[page_scanner] no keyword hits found")
        return search_result

    # Skip pages that are the sole page of a tree-selected node — those
    # already get scored individually at their true tree relevance.
    # Crucially, DO NOT skip pages that are merely *inside* a wide tree
    # node's [start..end] range: ``build_retrieved_pages`` will expand
    # the wide node into per-page RetrievedPage objects all sharing the
    # node's (low) summary-level score, which loses to lower-relevance
    # text pages during evidence ranking. The scanner's keyword score
    # is strictly more informative for those pages. Cross-page dedup
    # downstream (qa_engine/context/evidence_ranker.rank_evidence) keeps
    # the higher-scoring copy when both reach retrieved_pages.
    narrow_node_pages = {
        n.start_page for n in search_result.selected_nodes
        if n.start_page == n.end_page
    }

    added = 0
    top_score = 0.0
    for rank, hit in enumerate(hits):
        if hit["page_number"] in narrow_node_pages:
            continue
        node = _build_synthetic_node(hit, rank)
        search_result.selected_nodes.append(node)
        search_result.search_path.append(f"[kw] {node.title}")
        top_score = max(top_score, node.score)
        added += 1

    # Recompute the page_range to include the new pages.
    if search_result.selected_nodes:
        all_starts = [n.start_page for n in search_result.selected_nodes]
        all_ends   = [n.end_page   for n in search_result.selected_nodes]
        search_result.page_range = {"start": min(all_starts), "end": max(all_ends)}

    # Bump confidence if scanner found something stronger than the tree did.
    # Per-page raw scores are no longer capped at 1.0 (so the ranker can
    # differentiate equally-strong pages by hit count), but search-result
    # confidence is conventionally a 0..1 float — clamp here.
    new_conf = max(search_result.confidence, min(top_score, 1.0))
    if new_conf > search_result.confidence:
        search_result.confidence = round(new_conf, 4)

    search_result.search_stats["keyword_pages_added"] = added
    search_result.search_stats["keyword_top_score"]   = round(top_score, 4)

    if verbose:
        print(f"[page_scanner] added {added} keyword page(s); "
              f"top score={top_score:.2f}; confidence={search_result.confidence:.2f}")
        for hit in hits[:added]:
            preview = hit["snippet"].replace("\n", " ")[:100]
            print(f"  + page {hit['page_number']:>3}  score={hit['score']:.2f}  "
                  f"hits={hit['hits']}  {preview}")

    return search_result
