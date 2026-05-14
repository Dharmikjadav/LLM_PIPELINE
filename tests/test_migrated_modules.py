"""Tests for the three modules now delegating to ``lib.OllamaClient``.

We patch ``requests.get`` / ``requests.post`` once per test (via the
``patched_requests`` fixture) so no real Ollama is needed.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from query_engine.parser import OllamaQueryParser
from tree_index.summarizer import Summarizer
from hierarchy_detector.llm_analyzer import OllamaAnalyzer


# ── Migration sanity (every wrapper now owns a shared OllamaClient) ──────────

def test_query_parser_owns_shared_client():
    from lib.ollama_client import OllamaClient
    p = OllamaQueryParser()
    assert isinstance(p._client, OllamaClient)


def test_summarizer_owns_shared_client():
    from lib.ollama_client import OllamaClient
    s = Summarizer()
    assert isinstance(s._client, OllamaClient)


def test_analyzer_owns_shared_client():
    from lib.ollama_client import OllamaClient
    a = OllamaAnalyzer()
    assert isinstance(a._client, OllamaClient)


# ── is_available() routes through the shared client ──────────────────────────

def test_is_available_true(patched_requests):
    p = OllamaQueryParser(model="llama3.2")
    assert p.is_available() is True


def test_is_available_false_when_model_missing(monkeypatch, fake_tags_response):
    monkeypatch.setattr("requests.get", lambda *_, **__: fake_tags_response)
    p = OllamaQueryParser(model="not-a-real-model")
    assert p.is_available() is False


def test_is_available_caches(monkeypatch):
    """is_available should hit /api/tags only once across repeated calls."""
    call_count = {"n": 0}
    fake = MagicMock()
    fake.status_code = 200
    fake.json.return_value = {"models": [{"name": "llama3.2:latest"}]}
    fake.raise_for_status.return_value = None
    def counting_get(*_, **__):
        call_count["n"] += 1
        return fake
    monkeypatch.setattr("requests.get", counting_get)

    p = OllamaQueryParser(model="llama3.2")
    assert p.is_available() is True
    assert p.is_available() is True
    assert p.is_available() is True
    assert call_count["n"] == 1   # cached after first call


# ── Summarizer fallback when LLM disabled ─────────────────────────────────────

def test_summarizer_disabled_returns_snippet():
    s = Summarizer(enabled=False)
    out = s.summarize(
        title="Test",
        text_snippet="Hello world.",
        page_texts={1: "page text"},
        start_page=1,
        end_page=1,
    )
    assert "Hello world" in out


# ── End-to-end: parser.parse() with mocked JSON response ──────────────────────

def test_query_parser_parses_json_response(monkeypatch, fake_tags_response, fake_chat_json_response):
    monkeypatch.setattr("requests.get",  lambda *_, **__: fake_tags_response)
    monkeypatch.setattr("requests.post", lambda *_, **__: fake_chat_json_response)

    p = OllamaQueryParser(model="llama3.2")
    result = p.parse(
        query="What is Asia revenue growth?",
        intent_hint="financial_metric",
        entity_hints={"regions": [], "companies": [], "products": [],
                      "years": [], "currencies": [], "departments": [],
                      "metrics": []},
        keyword_hints=["asia", "revenue"],
    )
    assert result is not None
    assert result["intent"] == "financial_metric"
    assert "Asia" in result["entities"]["regions"]
    assert "revenue" in result["keywords"]
    assert 0.0 <= result["confidence"] <= 1.0
    assert "_latency_ms" in result


def test_query_parser_returns_none_when_unavailable(monkeypatch):
    """Parser must not raise when Ollama is down — it returns None."""
    def boom(*_, **__):
        raise ConnectionError("offline")
    monkeypatch.setattr("requests.get", boom)
    p = OllamaQueryParser()
    assert p.parse("any query", "definition", {}, []) is None
