"""
Pure-text node scorer — no embeddings, no vectors.

Scores each SearchNode against a QueryIntent using six signals:

  1. title_keyword   — keyword overlap between query keywords and node title
  2. phrase_match    — consecutive bigram phrases from query found in title
  3. title_section   — fuzzy match between likely_sections and node title
  4. summary_keyword — keyword overlap between query keywords and node summary
  5. entity_match    — entity presence (regions, metrics, years) in title+summary
  6. level_bonus     — reward nodes whose structural level fits the query intent

Final score = weighted sum x generic_header_penalty, normalised to [0.0, 1.0].

All matching is pure string operations (difflib + token sets).
No external dependencies beyond the Python stdlib.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from lib.finance_aliases import ALIASES as _FINANCE_ALIASES
from tree_search.models.search_node import SearchNode

# ── Weights for each scoring signal ───────────────────────────────────────────
_WEIGHTS = {
    "title_keyword":   0.40,   # primary signal (was 0.35)
    "phrase_match":    0.20,   # NEW: consecutive multi-word phrase in title
    "title_section":   0.15,   # was 0.25
    "summary_keyword": 0.15,   # was 0.20
    "entity_match":    0.07,   # was 0.15
    "level_bonus":     0.03,   # was 0.05
}

# Intent -> preferred structural levels (nodes at these levels get a bonus).
_INTENT_LEVEL_PREF: dict[str, list[str]] = {
    "financial_metric": ["section", "subchapter", "chapter"],
    "growth_trend":     ["section", "subchapter"],
    "comparison":       ["section", "subchapter", "chapter"],
    "table_lookup":     ["section", "subsection"],
    "definition":       ["subsection", "section"],
    "summary":          ["chapter", "title"],
    "explanation":      ["chapter", "subchapter", "section"],
    "yes_no":           ["section", "subchapter"],
    "page_reference":   ["section", "subsection"],
}

# Minimum score below which a node is considered irrelevant.
# Bumped from 0.08 — at 0.08 a node scoring 0.09 (one weak keyword hit out
# of many) was passing the gate, dragging unrelated annual-report sections
# into the QA evidence and burying the correct chapter.
RELEVANCE_THRESHOLD = 0.15

# Matches generic running-header titles that appear on every page of the PDF,
# e.g. "55 Annual Report 2020-21" or "Annual Report 2023-24".
_GENERIC_HEADER_RE = re.compile(r"annual\s+report\s+\d{4}", re.IGNORECASE)

# Matches leading page-number prefixes like "03 " or "99 " extracted from
# a document's own page-numbering scheme inside headings.
_PAGE_PREFIX_RE = re.compile(r"^\d{1,3}\s+")


def _normalize_title(title: str) -> str:
    """Strip leading page-number prefix from a section title.

    "03 Ten-Year Financial Highlights" -> "Ten-Year Financial Highlights"
    "55 Annual Report 2020-21"        -> "Annual Report 2020-21"
    """
    return _PAGE_PREFIX_RE.sub("", title).strip()


def _generic_header_penalty(title: str) -> float:
    """Return 0.15 for generic running-header nodes, 1.0 for content nodes.

    Nodes whose (raw) title matches 'Annual Report YYYY' appear on every page
    of annual reports and almost never contain the answer.

    The penalty was 0.3 but that still let noisy running-header pages
    accumulate enough scattered keyword hits to outscore the correct
    chapter (raw 0.8 × 0.3 = 0.24 still beat raw 0.27 × 1.0 = 0.27 by
    a hair). 0.15 demotes them aggressively enough to put a correct
    section above them.
    """
    return 0.15 if _GENERIC_HEADER_RE.search(title) else 1.0


def score_node(node: SearchNode, intent: dict) -> float:
    """Compute a relevance score for *node* against *intent*.

    Mutates node.score and node.score_breakdown in place.
    Returns the final score.
    """
    keywords        = [k.lower() for k in intent.get("keywords", [])]
    likely_sections = [s.lower() for s in intent.get("likely_sections", [])]
    entities        = intent.get("entities", {})
    query_intent    = intent.get("intent", "explanation")
    original_query  = intent.get("original_query") or intent.get("normalized_query") or ""

    raw_title     = node.title
    norm_title    = _normalize_title(raw_title).lower()
    summary_lower = node.summary.lower()
    combined      = f"{norm_title} {summary_lower}"

    breakdown = {
        "title_keyword":   _keyword_overlap(keywords, norm_title),
        "phrase_match":    _phrase_match(keywords, norm_title),
        "title_section":   _section_match(likely_sections, norm_title),
        "summary_keyword": _keyword_overlap(keywords, summary_lower),
        "entity_match":    _entity_match(entities, combined),
        "level_bonus":     _level_bonus(node.level, query_intent),
    }

    raw_score = sum(_WEIGHTS[k] * v for k, v in breakdown.items())

    # Quoted-phrase boost: when the user wrapped a term-of-art in quotes
    # (e.g. `"fair value hedge"`), reward nodes whose title or summary
    # contains the exact phrase. Treated as additive — capped at +0.30
    # — so a perfect quoted-phrase match can lift an otherwise mid-pack
    # node above noisy keyword-dense rivals. Applied BEFORE the
    # generic-header penalty so a running-header page that matches the
    # phrase still gets demoted.
    quoted_bonus = _quoted_phrase_bonus(original_query, combined)
    if quoted_bonus > 0:
        breakdown["quoted_phrase"] = quoted_bonus
        raw_score += quoted_bonus * 0.30

    penalty   = _generic_header_penalty(raw_title)
    final     = min(raw_score * penalty, 1.0)

    node.score = round(final, 6)
    node.score_breakdown = breakdown
    return node.score


# ── Quoted-phrase extraction ──────────────────────────────────────────────────

# Match double-quoted segments OR single-quoted segments. Smart quotes are
# normalised to ASCII before matching so " " " " all work.
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"|\'([^\']+)\'')


def _extract_quoted_phrases(query: str) -> list[str]:
    """Return any `"..."` or `'...'` segments from the query, lowercased."""
    if not query or '"' not in query and "'" not in query and "“" not in query:
        return []
    normalised = (
        query.replace("“", '"').replace("”", '"')
             .replace("‘", "'").replace("’", "'")
    )
    phrases: list[str] = []
    for m in _QUOTED_PHRASE_RE.finditer(normalised):
        phrase = (m.group(1) or m.group(2) or "").strip().lower()
        if len(phrase) >= 3:
            phrases.append(phrase)
    return phrases


def _quoted_phrase_bonus(query: str, text: str) -> float:
    """Return fraction of quoted phrases found in *text* (0.0 if none).

    Multiple quoted phrases score proportionally: if 2 of 2 phrases hit,
    bonus is 1.0 (× 0.30 in score_node = +0.30); 1 of 2 → 0.5; etc.
    """
    phrases = _extract_quoted_phrases(query)
    if not phrases:
        return 0.0
    text_lower = text.lower()
    hits = sum(1 for p in phrases if p in text_lower)
    return hits / len(phrases)


def score_nodes(nodes: list[SearchNode], intent: dict) -> list[SearchNode]:
    """Score a list of nodes and return them sorted by score descending."""
    for node in nodes:
        score_node(node, intent)
    return sorted(nodes, key=lambda n: n.score, reverse=True)


def filter_relevant(nodes: list[SearchNode], threshold: float = RELEVANCE_THRESHOLD) -> list[SearchNode]:
    """Return only nodes above the relevance threshold."""
    return [n for n in nodes if n.score >= threshold]


# ── Scoring sub-functions ──────────────────────────────────────────────────────

def _keyword_overlap(keywords: list[str], text: str) -> float:
    """Fraction of keywords that appear (whole word) in *text*."""
    if not keywords or not text:
        return 0.0
    words_in_text = set(re.findall(r"\b\w+\b", text.lower()))
    hits = sum(1 for kw in keywords if kw in words_in_text or _partial_hit(kw, words_in_text))
    return hits / len(keywords)


def _partial_hit(keyword: str, word_set: set[str]) -> bool:
    """Return True if any word in word_set starts with or contains keyword.

    Prefix gate raised from 4→5 chars: at 4 chars "rate" matched "rated",
    "rather", "ratio", flooding scores with false positives on report text.
    """
    return any(keyword in w or w.startswith(keyword[:5]) for w in word_set if len(keyword) >= 5)


def _phrase_match(keywords: list[str], title: str) -> float:
    """Score based on consecutive keyword bigrams found in title.

    Example:
        keywords = ["ten", "year", "financial", "highlights"]
        title    = "ten-year financial highlights"
        Bigrams  : ("ten","year"), ("year","financial"), ("financial","highlights")
        All 3 found -> score = 3/3 = 1.0

    Hyphens in titles are treated as spaces so "ten-year" matches "ten year".
    The full consecutive phrase is also checked as a fast-path shortcut.
    """
    if len(keywords) < 2 or not title:
        return 0.0

    title_norm = re.sub(r"[-_]", " ", title.lower())

    # Fast path: all keywords appear consecutively as a single phrase.
    full_phrase = " ".join(keywords)
    if full_phrase in title_norm:
        return 1.0

    # Bigram overlap.
    bigrams = [(keywords[i], keywords[i + 1]) for i in range(len(keywords) - 1)]
    hits = sum(1 for a, b in bigrams if f"{a} {b}" in title_norm)
    return hits / len(bigrams)


def _section_match(likely_sections: list[str], title: str) -> float:
    """Best fuzzy match score between any likely_section and the node title."""
    if not likely_sections or not title:
        return 0.0
    best = 0.0
    for section in likely_sections:
        overlap = _token_overlap(section, title)
        if overlap > best:
            best = overlap
        ratio = difflib.SequenceMatcher(None, section.lower(), title.lower()).ratio()
        if ratio > best:
            best = ratio
    return min(best, 1.0)


def _token_overlap(a: str, b: str) -> float:
    """Jaccard similarity of word-token sets."""
    ta = set(re.findall(r"\b\w{3,}\b", a.lower()))
    tb = set(re.findall(r"\b\w{3,}\b", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# Entity aliases now live in ``lib/finance_aliases.py`` as a single source
# of truth — same dict shape, symmetric closure (every term in a group
# maps to every other term), and far broader coverage (EPS, PAT, ROE,
# AUM, NAV, GMV, ARR, BVPS, FCF, CapEx, R&D, dividends, hedging, leases,
# provisions, geographies, management titles).
def _entity_appears(entity: str, text_lower: str) -> bool:
    """Return True if ``entity`` (or any alias) is a substring of ``text_lower``."""
    if entity in text_lower:
        return True
    for alias in _FINANCE_ALIASES.get(entity, ()):
        if alias.lower() in text_lower:
            return True
    return False


def _entity_match(entities: dict[str, list], text: str) -> float:
    """How many entity values appear in the node text (alias-aware)."""
    all_entities: list[str] = []
    for vals in entities.values():
        all_entities.extend([str(v).lower() for v in vals if v])

    if not all_entities:
        return 0.0

    text_lower = text.lower()
    hits = sum(1 for e in all_entities if _entity_appears(e, text_lower))
    return min(hits / len(all_entities), 1.0)


def _level_bonus(node_level: str, intent: str) -> float:
    """Small bonus when node level matches the expected level for this intent."""
    preferred = _INTENT_LEVEL_PREF.get(intent, [])
    if not preferred:
        return 0.3
    try:
        idx = preferred.index(node_level)
        return 1.0 - (idx * 0.3)
    except ValueError:
        return 0.1
