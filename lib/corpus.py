"""
Multi-document corpus management.

Layout
──────
A corpus is a directory containing multiple indexed PDFs, each in its own
subdirectory:

    <corpus_dir>/
      corpus_index.json                   # registry of all built docs
      <doc_id>/                           # one folder per indexed PDF
        pdf_parser/json/page_*.json
        pdf_parser/images/
        table_engine/json/tbl_*.json
        vision_engine/json/img_*.json
        hierarchy_detector/hierarchy.json
        tree_index/tree_index.json
        unified/page_*.json
        doc_meta.json                     # fast-scan summary: title, pages, top-level nodes

Doc IDs are derived from the source PDF's filename (lowercased, spaces →
underscores) unless overridden via ``--doc-id``.

Document selection
──────────────────
Given a user query, ``select_documents`` ranks docs in the corpus by
keyword overlap against each doc's title + top-level node summaries +
extracted metadata fields. Top-K are passed to tree-search; the rest
are skipped. This is purely deterministic — no LLM call.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any


CORPUS_INDEX_FILENAME = "corpus_index.json"
DOC_META_FILENAME     = "doc_meta.json"


# ── Doc paths ────────────────────────────────────────────────────────────────

@dataclass
class DocPaths:
    """Resolved on-disk paths for a single document inside the corpus."""

    root:               str   # e.g. corpus/sun_pharma_2021
    pages_dir:          str   # → root/pdf_parser
    tree_path:          str   # → root/tree_index/tree_index.json
    tables_dir:         str   # → root/table_engine
    images_dir:         str   # → root/vision_engine
    hierarchy_dir:      str   # → root/hierarchy_detector
    unified_dir:        str   # → root/unified
    kpi_dir:            str   # → root/kpis
    doc_meta_path:      str   # → root/doc_meta.json

    @staticmethod
    def from_root(root: str) -> "DocPaths":
        r = root.rstrip("/").rstrip("\\")
        return DocPaths(
            root=r,
            pages_dir=     os.path.join(r, "pdf_parser"),
            tree_path=     os.path.join(r, "tree_index", "tree_index.json"),
            tables_dir=    os.path.join(r, "table_engine"),
            images_dir=    os.path.join(r, "vision_engine"),
            hierarchy_dir= os.path.join(r, "hierarchy_detector"),
            unified_dir=   os.path.join(r, "unified"),
            kpi_dir=       os.path.join(r, "kpis"),
            doc_meta_path= os.path.join(r, DOC_META_FILENAME),
        )


# ── Document ─────────────────────────────────────────────────────────────────

@dataclass
class Document:
    """One indexed PDF in the corpus."""

    doc_id:        str
    title:         str
    source_pdf:    str
    total_pages:   int
    paths:         DocPaths
    summary_text:  str = ""                              # joined top-level node titles + summaries
    metadata:      dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id":      self.doc_id,
            "title":       self.title,
            "source_pdf":  self.source_pdf,
            "total_pages": self.total_pages,
            "root":        self.paths.root,
            "summary_text": self.summary_text[:1000],
            "metadata":    self.metadata,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Document":
        return Document(
            doc_id=     str(d["doc_id"]),
            title=      str(d.get("title", d["doc_id"])),
            source_pdf= str(d.get("source_pdf", "")),
            total_pages=int(d.get("total_pages", 0)),
            paths=      DocPaths.from_root(str(d["root"])),
            summary_text=str(d.get("summary_text", "")),
            metadata=   d.get("metadata", {}) or {},
        )


# ── Corpus index ─────────────────────────────────────────────────────────────

@dataclass
class Corpus:
    """A collection of indexed documents on disk."""

    corpus_dir: str
    documents:  list[Document]

    def __iter__(self):
        return iter(self.documents)

    def __len__(self) -> int:
        return len(self.documents)

    def by_id(self, doc_id: str) -> Document | None:
        for d in self.documents:
            if d.doc_id == doc_id:
                return d
        return None


def _derive_doc_id(source_pdf: str) -> str:
    """Lowercase + safe filename slug from the source PDF basename."""
    stem = Path(source_pdf).stem
    s = stem.lower().strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_\-]", "", s)
    return s or "doc"


def load_corpus(corpus_dir: str) -> Corpus:
    """Load every document registered in ``<corpus_dir>/corpus_index.json``.

    If the index is missing, scans subdirectories for ``doc_meta.json``
    files and rebuilds the registry on the fly (so the corpus survives a
    deleted/corrupt index).
    """
    corpus_dir = corpus_dir.rstrip("/").rstrip("\\")
    docs: list[Document] = []

    index_path = os.path.join(corpus_dir, CORPUS_INDEX_FILENAME)
    if os.path.isfile(index_path):
        try:
            with open(index_path, encoding="utf-8") as f:
                payload = json.load(f)
            for d in payload.get("documents", []):
                try:
                    docs.append(Document.from_dict(d))
                except Exception:
                    continue
            return Corpus(corpus_dir=corpus_dir, documents=docs)
        except Exception:
            pass

    # Fallback: scan subdirs for doc_meta.json files.
    if os.path.isdir(corpus_dir):
        for entry in sorted(os.listdir(corpus_dir)):
            sub = os.path.join(corpus_dir, entry)
            meta = os.path.join(sub, DOC_META_FILENAME)
            if os.path.isfile(meta):
                try:
                    with open(meta, encoding="utf-8") as f:
                        d = json.load(f)
                    if "root" not in d:
                        d["root"] = sub
                    if "doc_id" not in d:
                        d["doc_id"] = entry
                    docs.append(Document.from_dict(d))
                except Exception:
                    continue
    return Corpus(corpus_dir=corpus_dir, documents=docs)


def write_corpus_index(corpus: Corpus) -> str:
    """Persist the corpus registry to ``corpus_index.json``."""
    os.makedirs(corpus.corpus_dir, exist_ok=True)
    path = os.path.join(corpus.corpus_dir, CORPUS_INDEX_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {"documents": [d.to_dict() for d in corpus.documents]},
            f, ensure_ascii=False, indent=2,
        )
    return path


def write_doc_meta(doc: Document) -> str:
    """Write a fast-scan ``doc_meta.json`` next to the doc's outputs."""
    os.makedirs(doc.paths.root, exist_ok=True)
    payload = doc.to_dict()
    with open(doc.paths.doc_meta_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return doc.paths.doc_meta_path


def upsert_document(corpus_dir: str, doc: Document) -> Corpus:
    """Add or replace ``doc`` in the corpus registry."""
    corpus = load_corpus(corpus_dir)
    corpus.documents = [d for d in corpus.documents if d.doc_id != doc.doc_id]
    corpus.documents.append(doc)
    write_doc_meta(doc)
    write_corpus_index(corpus)
    return corpus


# ── Document construction from a finished build ──────────────────────────────

def build_document_from_outputs(
    doc_id: str,
    source_pdf: str,
    corpus_dir: str,
) -> Document:
    """After ``run_pipeline.py`` finishes, read the produced artefacts and
    build a ``Document`` with title, page count, and a summary_text suitable
    for keyword-based document selection.
    """
    root  = os.path.join(corpus_dir, doc_id)
    paths = DocPaths.from_root(root)

    # Pull title + total_pages from the tree (best source).
    title = doc_id.replace("_", " ").title()
    total_pages = 0
    summary_chunks: list[str] = []
    if os.path.isfile(paths.tree_path):
        try:
            with open(paths.tree_path, encoding="utf-8") as f:
                tree = json.load(f)
            total_pages = int(tree.get("total_pages", 0))
            md = tree.get("metadata") or {}
            t = md.get("doc_name") or md.get("title")
            if t:
                title = str(t)
            for n in tree.get("children", [])[:30]:
                summary_chunks.append(str(n.get("title", "")))
                if n.get("summary"):
                    summary_chunks.append(str(n["summary"])[:200])
        except Exception:
            pass

    # Aggregate page-level metadata fields (CIN, GSTIN, ...) for fast lookup.
    aggregated_fields: dict[str, str] = {}
    pages_json_dir = os.path.join(paths.pages_dir, "json")
    if os.path.isdir(pages_json_dir):
        for fname in os.listdir(pages_json_dir):
            if not fname.startswith("page_") or not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(pages_json_dir, fname), encoding="utf-8") as f:
                    page = json.load(f)
                fields = (page.get("metadata") or {}).get("fields") or {}
                for k, v in fields.items():
                    aggregated_fields.setdefault(k, v)
            except Exception:
                continue

    return Document(
        doc_id=doc_id,
        title=title,
        source_pdf=source_pdf,
        total_pages=total_pages,
        paths=paths,
        summary_text="\n".join(summary_chunks),
        metadata={"aggregated_fields": aggregated_fields},
    )


# ── Document selection ──────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) >= 3]


def _score_document(query_tokens: list[str], doc: Document) -> float:
    """Keyword overlap score: doc title weighted x3, summary x1, fields x2.

    The raw weighted-sum is then length-normalised by ``log(1 + summary
    haystack length)`` so that documents with very long summaries don't
    automatically outrank shorter docs on the same query. Without
    normalisation, a 200-page annual report's summary tokens dominate a
    20-page presentation deck on every query, even when the deck is more
    relevant.
    """
    import math  # noqa: PLC0415 — local import to keep top-level imports stable

    if not query_tokens:
        return 0.0
    haystack_title = " " + " ".join(_tokenize(doc.title)) + " "
    haystack_summary = " " + " ".join(_tokenize(doc.summary_text)) + " "
    fields_text = " ".join(str(v) for v in (doc.metadata.get("aggregated_fields") or {}).values())
    haystack_fields  = " " + " ".join(_tokenize(fields_text)) + " "

    raw = 0.0
    for tok in query_tokens:
        t = " " + tok + " "
        if t in haystack_title:
            raw += 3.0
        if t in haystack_summary:
            raw += 1.0
        if t in haystack_fields:
            raw += 2.0

    # Length-normalise on the summary (the longest haystack); title +
    # field counts are bounded so normalising on summary alone is enough.
    summary_len = max(len(haystack_summary), 1)
    return raw / math.log1p(summary_len)


def select_documents(
    query: str,
    corpus: Corpus,
    top_k: int = 3,
    min_score: float = 0.5,
) -> list[Document]:
    """Pick the most-relevant documents for ``query``.

    If no document scores above ``min_score`` (e.g. the query is too generic),
    falls back to returning ALL documents — the multi-doc retriever can then
    decide what to do.
    """
    if not corpus.documents:
        return []

    if len(corpus.documents) == 1:
        return list(corpus.documents)

    tokens = _tokenize(query)
    scored = [(d, _score_document(tokens, d)) for d in corpus.documents]
    scored.sort(key=lambda x: x[1], reverse=True)

    above = [d for d, s in scored if s >= min_score]
    if not above:
        # Couldn't disambiguate; return all so the next stage still runs.
        return list(corpus.documents)
    return above[:top_k]
