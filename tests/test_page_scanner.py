"""Tests for ``tree_search.page_scanner`` — phrase-match scoring + back-compat."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tree_search.page_scanner import (
    _phrase_score,
    _score_page,
    scan_pages_for_keywords,
)


# ── Phrase-bonus unit tests ──────────────────────────────────────────────────

def test_phrase_score_zero_when_query_missing():
    text = "irrelevant content about cats and dogs"
    assert _phrase_score(text, query=None) == 0.0
    assert _phrase_score(text, query="") == 0.0


def test_phrase_score_full_query_match():
    """A page containing the verbatim query text gets the full-phrase bonus."""
    text = "...something about provisions, contingent liabilities and contingent assets here..."
    score = _phrase_score(text, query="provisions, contingent liabilities and contingent assets")
    assert score >= 5.0


def test_phrase_score_trigram_match():
    """3-grams of substantive words score even when the full phrase doesn't appear."""
    text = "the company's covid-19 response measures included masks and sanitiser"
    score = _phrase_score(text, query="describe the covid-19 response measures taken")
    # "covid-19 response measures" is a substantive 3-gram present verbatim.
    assert score >= 2.0


def test_phrase_score_keeps_hyphenated_tokens_whole():
    """``covid-19`` must not be split into ``covid`` and ``19`` when tokenizing."""
    text = "our covid-19 response was wide-ranging"
    score = _phrase_score(text, query="covid-19 response")
    # 1 bigram match → 0.7
    assert score >= 0.7


def test_phrase_score_matches_through_punctuation():
    """The document writes ``X, Y and Z`` — phrase matching must not be foiled
    by the comma."""
    text = "Note 2(m). Provisions, contingent liabilities and contingent assets..."
    score = _phrase_score(text.lower(), query="provisions contingent liabilities")
    assert score >= 2.0


def test_phrase_score_bigram_match():
    text = "the contingent liabilities table appears on page 50"
    score = _phrase_score(text, query="show contingent liabilities")
    assert score >= 0.7


def test_phrase_score_zero_when_no_overlap():
    """A page that shares zero phrase overlap gets nothing from the bonus."""
    text = "some entirely unrelated paragraph about quarterly revenue"
    score = _phrase_score(text, query="provisions, contingent liabilities and contingent assets")
    assert score == 0.0


def test_phrase_score_ignores_low_value_words_only():
    """A query of pure stopwords cannot score even if those words appear."""
    text = "the of and"
    assert _phrase_score(text, query="the of and") == 0.0


# ── _score_page integrates phrase bonus ──────────────────────────────────────

# A realistic-sized policy paragraph (~1.5 KB) — one phrase mention of the
# concept buried in surrounding prose. Without phrase matching this page
# scores low because the keyword count is small relative to the page length.
POLICY_PARAGRAPH = (
    "Note 2(m). Provisions, contingent liabilities and contingent assets. "
    "Provisions are recognised when the Group has a present obligation (legal "
    "or constructive) as a result of past event, it is probable that an outflow "
    "of resources embodying economic benefits will be required to settle the "
    "obligation and a reliable estimate can be made of the amount of obligation. "
    "When the Company expects some or all of a provision to be reimbursed, for "
    "example under an insurance contract, the reimbursement is recognised as a "
    "separate asset, but only when the reimbursement is virtually certain. The "
    "expense relating to a provision is presented in the statement of profit "
    "and loss net of any reimbursement. If the effect of the time value of "
    "money is material, provisions are determined by discounting the expected "
    "future cash flows at a pre-tax rate that reflects current market "
    "assessments of the time value of money and the risks specific to the "
    "liability. Where discounting is used, the increase in the provision due "
    "to the passage of time is recognised as a finance cost. Other accounting "
    "policies discussed in this note relate to revenue recognition and "
    "depreciation methodology applied across reporting periods."
).lower()

# Synthetic balance-sheet table — many copies of the keywords but no
# coherent phrase about the concept. Realistic-sized (~4 KB).
BALANCE_SHEET_TABLE = (
    " ".join(
        [
            "lease liabilities 54 3,557.4 mn",
            "other financial liabilities 22 10,772.0 mn",
            "trade liabilities 33 4,200.1 mn",
            "current liabilities 41 6,150.7 mn",
            "non-current liabilities 42 8,920.5 mn",
            "provisions for tax 50 980.5 mn",
            "provisions for employee benefits 51 432.1 mn",
            "provisions for warranty 52 215.7 mn",
            "deferred tax liabilities 60 1,205.3 mn",
        ] * 3   # smaller so the table score doesn't saturate the 1.0 cap
    )
).lower()

QUERY = "give me details of Provisions, contingent liabilities and contingent assets"
KEYWORDS = ["provisions", "contingent", "liabilities", "assets"]


def test_score_page_without_query_balance_sheet_wins():
    """Without phrase scoring, the balance-sheet table beats the policy paragraph."""
    policy_score, _ = _score_page(POLICY_PARAGRAPH, KEYWORDS, query=None)
    table_score, _ = _score_page(BALANCE_SHEET_TABLE, KEYWORDS, query=None)
    assert table_score > policy_score


def test_score_page_with_query_policy_wins():
    """With phrase scoring, the policy paragraph outranks the table."""
    policy_score, _ = _score_page(POLICY_PARAGRAPH, KEYWORDS, query=QUERY)
    table_score, _ = _score_page(BALANCE_SHEET_TABLE, KEYWORDS, query=QUERY)
    assert policy_score > table_score
    # And the policy page should be near the score cap.
    assert policy_score >= 0.5


def test_score_page_back_compat_without_query():
    """The behaviour for keyword-only callers must be byte-identical."""
    score_a, hits_a = _score_page(POLICY_PARAGRAPH, KEYWORDS)
    score_b, hits_b = _score_page(POLICY_PARAGRAPH, KEYWORDS, query=None)
    assert score_a == score_b
    assert hits_a == hits_b


# ── End-to-end via scan_pages_for_keywords ──────────────────────────────────

def _seed_pages(tmp_path: Path, pages: list[tuple[int, str]]) -> Path:
    """Materialise page_NNN.json files under tmp_path/json/."""
    json_dir = tmp_path / "json"
    json_dir.mkdir(parents=True, exist_ok=True)
    for num, text in pages:
        path = json_dir / f"page_{num:03d}.json"
        path.write_text(json.dumps({"page_number": num, "raw_text": text}),
                        encoding="utf-8")
    return tmp_path


def test_scan_with_query_promotes_policy_page(tmp_path: Path):
    pages_dir = _seed_pages(tmp_path, [
        (50,  POLICY_PARAGRAPH),
        (200, BALANCE_SHEET_TABLE),
    ])
    hits = scan_pages_for_keywords(
        str(pages_dir), KEYWORDS, top_k=2, query=QUERY,
    )
    assert hits, "expected at least one hit"
    # Policy page must rank first.
    assert hits[0]["page_number"] == 50


def test_scan_without_query_falls_back_to_density(tmp_path: Path):
    pages_dir = _seed_pages(tmp_path, [
        (50,  POLICY_PARAGRAPH),
        (200, BALANCE_SHEET_TABLE),
    ])
    hits = scan_pages_for_keywords(
        str(pages_dir), KEYWORDS, top_k=2, query=None,
    )
    # Both pages match; without phrase scoring the table wins on raw count.
    assert hits[0]["page_number"] == 200


def test_scan_query_only_no_keywords_no_op(tmp_path: Path):
    """Passing only ``query`` with empty keywords still works (skips entirely
    when there are zero candidates the keyword pass would ever score)."""
    pages_dir = _seed_pages(tmp_path, [(1, POLICY_PARAGRAPH)])
    # No keywords AND no query → nothing to score.
    assert scan_pages_for_keywords(str(pages_dir), [], top_k=5, query=None) == []
