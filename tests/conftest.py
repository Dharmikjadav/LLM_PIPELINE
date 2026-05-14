"""
Shared pytest fixtures.

The whole pipeline talks to Ollama via ``lib.ollama_client.OllamaClient``.
Tests **never** hit the real server — every fixture below mocks the HTTP layer
so the suite runs offline, in CI, with no Ollama installation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

# Ensure the project root is on sys.path so `import lib.ollama_client` works
# from any CWD pytest is invoked from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Building blocks ──────────────────────────────────────────────────────────

def _mock_response(status: int = 200, json_body: Any = None, text: str = "") -> MagicMock:
    """Construct a fake `requests.Response`-like object."""
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_body if json_body is not None else {}
    resp.text = text or json.dumps(json_body or {})
    resp.raise_for_status.return_value = None
    return resp


# ── High-level fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def fake_tags_response():
    """Stand-in for `GET /api/tags` listing two installed models."""
    return _mock_response(200, {
        "models": [
            {"name": "llama3.2:latest", "size": 2_000_000_000},
            {"name": "qwen2.5:3b",     "size": 1_900_000_000},
        ],
    })


@pytest.fixture
def fake_chat_response():
    """Stand-in for `POST /api/chat` with a plain-text reply."""
    return _mock_response(200, {
        "message": {"role": "assistant", "content": "OK"},
        "done":    True,
    })


@pytest.fixture
def fake_chat_json_response():
    """Stand-in for `POST /api/chat` with a JSON-string reply."""
    return _mock_response(200, {
        "message": {
            "role": "assistant",
            "content": json.dumps({
                "main_topic": "revenue",
                "intent":     "financial_metric",
                "entities":   {"regions": ["Asia"], "years": [],
                               "companies": [], "products": [],
                               "currencies": [], "departments": [],
                               "metrics": ["revenue"]},
                "likely_sections": ["financial highlights"],
                "keywords": ["revenue", "asia", "growth"],
                "requires_table_data": True,
                "requires_comparison": False,
                "answer_type": "numeric",
                "confidence": 0.9,
            }),
        },
        "done": True,
    })


@pytest.fixture
def patched_requests(monkeypatch, fake_tags_response, fake_chat_response):
    """Patch ``requests.get`` and ``requests.post`` for the entire test.

    By default ``GET /api/tags`` returns two models and ``POST /api/chat``
    returns the literal text "OK". Override per-test by re-patching after
    this fixture loads.
    """
    import requests as _requests
    monkeypatch.setattr(_requests, "get",  lambda *_, **__: fake_tags_response)
    monkeypatch.setattr(_requests, "post", lambda *_, **__: fake_chat_response)
    return _requests
