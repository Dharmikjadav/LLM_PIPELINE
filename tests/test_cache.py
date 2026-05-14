"""Tests for ``lib.cache`` — stage-completion markers."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from lib.cache import (
    clear_marker,
    is_done,
    mark_done,
    pdf_signature,
)


# ── Round-trip ───────────────────────────────────────────────────────────────

def test_mark_then_is_done(tmp_path: Path):
    out = str(tmp_path)
    assert is_done(out, "stage_x") is False
    mark_done(out, "stage_x")
    assert is_done(out, "stage_x") is True


def test_payload_must_match(tmp_path: Path):
    out = str(tmp_path)
    mark_done(out, "stage_x", {"size": 1234})
    assert is_done(out, "stage_x", {"size": 1234}) is True
    assert is_done(out, "stage_x", {"size": 5678}) is False


def test_payload_with_extra_recorded_keys_still_matches(tmp_path: Path):
    out = str(tmp_path)
    # Recorded payload is a superset of expected — should still match.
    mark_done(out, "stage_x", {"size": 1234, "mtime": 999})
    assert is_done(out, "stage_x", {"size": 1234}) is True


def test_clear_marker(tmp_path: Path):
    out = str(tmp_path)
    mark_done(out, "stage_x")
    assert is_done(out, "stage_x") is True
    assert clear_marker(out, "stage_x") is True
    assert is_done(out, "stage_x") is False


def test_clear_missing_marker_returns_false(tmp_path: Path):
    assert clear_marker(str(tmp_path), "never_existed") is False


def test_is_done_with_corrupt_marker_returns_false(tmp_path: Path):
    """A garbled marker file shouldn't crash; treat as not-done."""
    path = tmp_path / "_done_stage_x.json"
    path.write_text("not valid json")
    assert is_done(str(tmp_path), "stage_x", {"size": 1}) is False


# ── pdf_signature ────────────────────────────────────────────────────────────

def test_pdf_signature_includes_size_and_mtime(tmp_path: Path):
    p = tmp_path / "fake.pdf"
    p.write_bytes(b"PDF content")
    sig = pdf_signature(str(p))
    assert "pdf_path" in sig
    assert sig["size"] == len(b"PDF content")
    assert isinstance(sig["mtime"], int)


def test_pdf_signature_changes_when_size_changes(tmp_path: Path):
    p = tmp_path / "fake.pdf"
    p.write_bytes(b"AAA")
    sig1 = pdf_signature(str(p))
    p.write_bytes(b"AAABBB")
    sig2 = pdf_signature(str(p))
    assert sig1["size"] != sig2["size"]


def test_pdf_signature_missing_file_returns_path_only(tmp_path: Path):
    sig = pdf_signature(str(tmp_path / "nonexistent.pdf"))
    assert "pdf_path" in sig
    assert "size" not in sig


# ── End-to-end "skip if matched" flow ───────────────────────────────────────

def test_signature_round_trip(tmp_path: Path):
    """Simulate ``run_pipeline.py --from-cache`` flow."""
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(b"DUMMY PDF BYTES")
    out = str(tmp_path / "stage")

    # First run: nothing cached.
    sig = pdf_signature(str(pdf))
    assert is_done(out, "pdf_parser", sig) is False

    # Stage runs and marks done.
    mark_done(out, "pdf_parser", sig)

    # Second run with same PDF: skipped.
    assert is_done(out, "pdf_parser", sig) is True

    # User edits the PDF: cache invalidated.
    pdf.write_bytes(b"DUMMY PDF BYTES (edited, longer)")
    new_sig = pdf_signature(str(pdf))
    assert is_done(out, "pdf_parser", new_sig) is False
