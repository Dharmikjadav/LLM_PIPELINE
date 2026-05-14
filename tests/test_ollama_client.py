"""Tests for `lib.ollama_client.OllamaClient` (the shared HTTP client)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from lib.ollama_client import OllamaClient


def test_health_check_true(monkeypatch, fake_tags_response):
    monkeypatch.setattr("requests.get", lambda *_, **__: fake_tags_response)
    assert OllamaClient().health_check() is True


def test_health_check_false_on_connection_error(monkeypatch):
    def boom(*_, **__):
        raise ConnectionError("nope")
    monkeypatch.setattr("requests.get", boom)
    assert OllamaClient().health_check() is False


def test_list_models(monkeypatch, fake_tags_response):
    monkeypatch.setattr("requests.get", lambda *_, **__: fake_tags_response)
    assert OllamaClient().list_models() == ["llama3.2:latest", "qwen2.5:3b"]


def test_is_model_available_matches_bare_name(monkeypatch, fake_tags_response):
    monkeypatch.setattr("requests.get", lambda *_, **__: fake_tags_response)
    c = OllamaClient()
    assert c.is_model_available("llama3.2") is True          # bare name
    assert c.is_model_available("llama3.2:latest") is True   # exact tag
    assert c.is_model_available("qwen2.5:3b") is True        # exact tag
    assert c.is_model_available("moondream") is False        # not present


def test_count_tokens_is_offline():
    """count_tokens MUST never call the network — verify it returns instantly."""
    c = OllamaClient()
    assert c.count_tokens("hello world " * 100) == 1200 // 4
    assert c.count_tokens("") == 0


def test_chat_returns_message_content(monkeypatch, fake_chat_response, fake_tags_response):
    monkeypatch.setattr("requests.get",  lambda *_, **__: fake_tags_response)
    monkeypatch.setattr("requests.post", lambda *_, **__: fake_chat_response)
    reply = OllamaClient().chat([{"role": "user", "content": "ping"}])
    assert reply == "OK"


def test_chat_passes_through_extra_options(monkeypatch, fake_chat_response):
    captured: dict = {}
    def capture_post(*_, **kwargs):
        captured.update(kwargs.get("json", {}))
        return fake_chat_response
    monkeypatch.setattr("requests.post", capture_post)
    OllamaClient().chat(
        [{"role": "user", "content": "ping"}],
        temperature=0.7,
        json_mode=True,
        extra_options={"top_p": 0.9, "num_predict": 32},
    )
    assert captured["format"] == "json"
    assert captured["options"]["temperature"] == 0.7
    assert captured["options"]["top_p"] == 0.9
    assert captured["options"]["num_predict"] == 32


def test_chat_returns_empty_on_5xx(monkeypatch):
    bad = MagicMock()
    bad.status_code = 503
    bad.text = "service unavailable"
    monkeypatch.setattr("requests.post", lambda *_, **__: bad)
    # Patch tags too in case retries hit health check
    monkeypatch.setattr("requests.get", lambda *_, **__: bad)
    reply = OllamaClient().chat(
        [{"role": "user", "content": "ping"}],
        max_retries=1,
    )
    assert reply == ""


def test_generate_two_messages(monkeypatch, fake_chat_response):
    captured: dict = {}
    def capture_post(*_, **kwargs):
        captured.update(kwargs.get("json", {}))
        return fake_chat_response
    monkeypatch.setattr("requests.post", capture_post)
    OllamaClient().generate(system="you are helpful", user="say hi")
    assert captured["messages"][0] == {"role": "system", "content": "you are helpful"}
    assert captured["messages"][1] == {"role": "user",   "content": "say hi"}


def test_chat_attaches_base64_image_for_vision(monkeypatch, tmp_path, fake_chat_response):
    # Write a tiny "image" file (content doesn't matter — base64 just encodes bytes).
    img = tmp_path / "tiny.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

    captured: dict = {}
    def capture_post(*_, **kwargs):
        captured.update(kwargs.get("json", {}))
        return fake_chat_response
    monkeypatch.setattr("requests.post", capture_post)

    OllamaClient().chat(
        [{"role": "user", "content": "describe"}],
        vision=True,
        image_paths=[str(img)],
    )
    user_msg = captured["messages"][-1]
    assert "images" in user_msg
    assert len(user_msg["images"]) == 1
    assert user_msg["images"][0]  # non-empty base64 string


def test_chat_default_uses_127_loopback():
    """OllamaClient must default to 127.0.0.1, not 'localhost', so it works
    when DNS isn't reachable (offline machines)."""
    c = OllamaClient()
    assert "127.0.0.1" in c.host
