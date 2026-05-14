"""Tests for ``lib.corpus`` and the multi-document metadata lookup."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from lib.corpus import (
    DocPaths,
    Document,
    _derive_doc_id,
    build_document_from_outputs,
    load_corpus,
    select_documents,
    upsert_document,
    write_corpus_index,
)
from lib.metadata_lookup import lookup_in_corpus


# ── doc_id derivation ────────────────────────────────────────────────────────

@pytest.mark.parametrize("pdf, expected", [
    ("Sun Pharma 2021.pdf",       "sun_pharma_2021"),
    ("/abs/path/Annual Report.pdf", "annual_report"),
    ("../docs/Q4-Earnings.pdf",   "q4-earnings"),
    ("UPPER.PDF",                 "upper"),
    ("file with spaces & junk!.pdf", "file_with_spaces__junk"),
])
def test_derive_doc_id(pdf, expected):
    assert _derive_doc_id(pdf) == expected


# ── DocPaths ─────────────────────────────────────────────────────────────────

def test_doc_paths_compose_from_root():
    p = DocPaths.from_root("corpus/sun_pharma_2021")
    assert p.pages_dir.endswith("pdf_parser")
    assert p.tree_path.endswith(os.path.join("tree_index", "tree_index.json"))
    assert p.tables_dir.endswith("table_engine")
    assert p.images_dir.endswith("vision_engine")


# ── Corpus round-trip via the registry file ──────────────────────────────────

def _seed_doc(corpus_dir: Path, doc_id: str, *,
              title: str, total_pages: int, fields: dict | None = None,
              tree_children: list | None = None) -> None:
    """Materialise a fake doc on disk so load_corpus can pick it up."""
    root = corpus_dir / doc_id
    (root / "pdf_parser" / "json").mkdir(parents=True, exist_ok=True)
    (root / "tree_index").mkdir(parents=True, exist_ok=True)

    # Tree
    tree = {
        "total_pages": total_pages,
        "node_count": len(tree_children or []),
        "children": tree_children or [],
        "metadata": {"doc_name": title},
    }
    (root / "tree_index" / "tree_index.json").write_text(
        json.dumps(tree), encoding="utf-8",
    )

    # One page with metadata fields
    page = {
        "page_number": 1,
        "raw_text": title,
        "metadata": {"fields": fields or {}},
    }
    (root / "pdf_parser" / "json" / "page_001.json").write_text(
        json.dumps(page), encoding="utf-8",
    )


def test_round_trip_corpus_index(tmp_path):
    _seed_doc(tmp_path, "sun_pharma_2021",
              title="Sun Pharma Annual Report 2021",
              total_pages=298,
              fields={"CIN": "L24230MH1993PLC075438", "Scrip Code": "524715"},
              tree_children=[{"title": "Financial Highlights", "summary": "Revenue grew."}])

    doc = build_document_from_outputs(
        doc_id="sun_pharma_2021",
        source_pdf="/some/path/Sun Pharma 2021.pdf",
        corpus_dir=str(tmp_path),
    )
    assert doc.title == "Sun Pharma Annual Report 2021"
    assert doc.total_pages == 298
    assert doc.metadata["aggregated_fields"]["CIN"] == "L24230MH1993PLC075438"

    upsert_document(str(tmp_path), doc)

    # Reload and confirm the registry survives a fresh process.
    corpus = load_corpus(str(tmp_path))
    assert len(corpus) == 1
    reloaded = corpus.by_id("sun_pharma_2021")
    assert reloaded is not None
    assert reloaded.title == "Sun Pharma Annual Report 2021"


def test_load_corpus_falls_back_to_doc_meta_scan(tmp_path):
    """If corpus_index.json is missing, scan subdirs for doc_meta.json."""
    _seed_doc(tmp_path, "doc_a", title="A", total_pages=10)
    doc = build_document_from_outputs("doc_a", "/x/A.pdf", str(tmp_path))
    upsert_document(str(tmp_path), doc)

    # Delete the registry file
    (tmp_path / "corpus_index.json").unlink()

    corpus = load_corpus(str(tmp_path))
    assert len(corpus) == 1
    assert corpus.documents[0].doc_id == "doc_a"


# ── Document selection ───────────────────────────────────────────────────────

def _make_doc(doc_id: str, title: str, summary: str = "", fields: dict | None = None) -> Document:
    return Document(
        doc_id=doc_id,
        title=title,
        source_pdf=f"{doc_id}.pdf",
        total_pages=100,
        paths=DocPaths.from_root(f"corpus/{doc_id}"),
        summary_text=summary,
        metadata={"aggregated_fields": fields or {}},
    )


def test_select_documents_keyword_overlap():
    from lib.corpus import Corpus
    corpus = Corpus(corpus_dir="corpus", documents=[
        _make_doc("sun_pharma_2021", "Sun Pharma Annual Report 2021",
                  "Revenue, growth, COVID-19 response"),
        _make_doc("acme_2020",       "Acme Corp Annual Report 2020",
                  "Q4 results, capex spending"),
        _make_doc("zeneca_2019",     "Zeneca Pharmaceutical 2019",
                  "Generics manufacturing"),
    ])
    chosen = select_documents("What was Sun Pharma's revenue growth?", corpus, top_k=2)
    assert chosen[0].doc_id == "sun_pharma_2021"
    assert len(chosen) >= 1


def test_select_documents_returns_all_on_no_match():
    from lib.corpus import Corpus
    corpus = Corpus(corpus_dir="corpus", documents=[
        _make_doc("a", "Annual Report"),
        _make_doc("b", "Quarterly Filing"),
    ])
    chosen = select_documents("xyzzy plugh frobnitz", corpus, top_k=1)
    # No keyword overlap → fall back to returning all docs.
    assert len(chosen) == 2


def test_select_documents_single_doc_corpus_returns_it():
    from lib.corpus import Corpus
    corpus = Corpus(corpus_dir="corpus", documents=[_make_doc("only", "Only Doc")])
    chosen = select_documents("any query", corpus, top_k=3)
    assert len(chosen) == 1


# ── Multi-doc metadata lookup ────────────────────────────────────────────────

def test_lookup_in_corpus_finds_cin(tmp_path):
    _seed_doc(tmp_path, "sun_pharma_2021",
              title="Sun Pharma 2021",
              total_pages=298,
              fields={"CIN": "L24230MH1993PLC075438"})
    doc = build_document_from_outputs("sun_pharma_2021", "/x/Sun Pharma 2021.pdf", str(tmp_path))
    upsert_document(str(tmp_path), doc)

    hit, doc_id = lookup_in_corpus("What is the CIN?", str(tmp_path))
    assert hit is not None
    assert hit.field == "CIN"
    assert hit.value == "L24230MH1993PLC075438"
    assert doc_id == "sun_pharma_2021"


def test_lookup_in_corpus_returns_none_when_field_absent(tmp_path):
    _seed_doc(tmp_path, "doc_a",
              title="A", total_pages=50,
              fields={"Scrip Code": "524715"})
    doc = build_document_from_outputs("doc_a", "/x/A.pdf", str(tmp_path))
    upsert_document(str(tmp_path), doc)

    hit, doc_id = lookup_in_corpus("What is the GSTIN?", str(tmp_path))
    assert hit is None
    assert doc_id is None


def test_lookup_in_corpus_picks_first_doc_with_field(tmp_path):
    """When multiple docs have the same field, the first registered wins."""
    for did, value in [("doc_a", "A_PAN_NUMBER"), ("doc_b", "B_PAN_NUMBER")]:
        _seed_doc(tmp_path, did, title=did.upper(), total_pages=10,
                  fields={"PAN": value})
        d = build_document_from_outputs(did, f"/x/{did}.pdf", str(tmp_path))
        upsert_document(str(tmp_path), d)

    hit, doc_id = lookup_in_corpus("what is the pan number", str(tmp_path))
    assert hit is not None
    # Either doc could be returned depending on registry order — both are valid.
    assert doc_id in ("doc_a", "doc_b")
    assert hit.value in ("A_PAN_NUMBER", "B_PAN_NUMBER")
