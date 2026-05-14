"""
ContextAssembler — packs all evidence into a single LLM context block.

Budget management
─────────────────
Total context budget is split across evidence types (defaults — see
``qa_engine/config.py`` ``*_BUDGET_FRACTION``; the query router may
override per-query via ``budget_overrides``):
  tables       50% → highest priority, most informative for numeric queries
  text         25% → page text + node summaries
  images       25% → chart/image analysis summaries

On chart-keyword queries (and when the router has NOT already supplied
overrides), 20% of the table budget is shifted to images, so charts
have headroom on visual questions.

The assembler respects the budget and stops adding items once the budget
for that type is exhausted. Remaining budget from one type is NOT transferred
to another to avoid crowding out lower-priority evidence types.

Output format
─────────────
  === EVIDENCE FROM DOCUMENT ===

  [TABLE — Page 42, Regional Revenue Performance (USD Million)]
  | Region | Revenue | Growth |
  ...

  [TEXT — Page 42, Regional Revenue]
  Asia demonstrated strong growth...

  [CHART (bar_chart) — Page 43, Revenue by Geography]
  Summary: Asia leads at 20%...

  === END EVIDENCE ===
"""

from __future__ import annotations

from typing import Any

from qa_engine import config
from qa_engine.context.evidence_ranker import rank_evidence
from qa_engine.context.table_serializer import table_to_markdown
from qa_engine.models.qa_request import RetrievedPage
from lib.finance_aliases import CHART_KEYWORDS as _CHART_KEYWORDS
from lib.token_estimate import estimate_tokens

_HEADER = "=== EVIDENCE FROM DOCUMENT ==="
_FOOTER = "=== END EVIDENCE ==="

# Chart keywords now come from ``lib/finance_aliases.py`` — same set the
# query router uses, so a chart query's budget shift fires consistently
# regardless of which path (router override vs assembler shortcut)
# noticed it first.


class ContextAssembler:
    """Assemble evidence from retrieved pages into a prompt-ready block."""

    def build(
        self,
        retrieved_pages: list[RetrievedPage],
        intent: dict[str, Any] | None = None,
        search_result: dict[str, Any] | None = None,
        budget_overrides: dict[str, float] | None = None,
        model_name: str | None = None,
        budget_multiplier: float = 1.0,
        top_k_multiplier: float = 1.0,
    ) -> tuple[str, list[dict[str, Any]], bool]:
        """Build the evidence block and return it with a list of items used.

        Args:
            retrieved_pages:  Pages with text, tables, images.
            intent:           QueryIntent dict (affects table vs text priority).
            search_result:    SearchResult dict (used for the search path context).
            budget_overrides: Optional fractions overriding the defaults.
                              Keys: ``TABLE_BUDGET_FRACTION``,
                              ``TEXT_BUDGET_FRACTION``,
                              ``IMAGE_BUDGET_FRACTION``. Produced by
                              ``lib.query_router.route_query``. When the three
                              don't sum to 1.0 the values are used as-is — no
                              normalisation, since the router is responsible
                              for sane proportions.
            model_name:       Ollama model that will consume the evidence;
                              budget auto-shrinks for 3B-or-smaller models
                              via ``config.context_budget_for``. None →
                              default (4K tokens).
            budget_multiplier: Scale the total budget. The QA engine sets
                              this >1.0 for the confidence-aware retry path.
            top_k_multiplier: Scale the per-type top-k caps
                              (``MAX_TABLES_IN_CONTEXT``, ``MAX_IMAGE_SUMMARIES``).
                              Defaults to 1.0; the retry-on-not-found path
                              passes 2.0 so a confident retrieval can widen
                              its evidence on the second attempt.

        Returns:
            (evidence_block_str, evidence_items_used, was_truncated)
            evidence_block_str is empty if no evidence is available.
            was_truncated is True if a text item was clipped to fit the
            budget OR a table was skipped because it didn't fit. The
            QAEngine retry-on-not-found path uses this to decide whether
            re-running with a larger budget is worth the second LLM call.
        """
        if not retrieved_pages:
            return "", [], False

        # Compute per-type budgets — start from a model-aware default and
        # let the query router override individual fractions when present.
        # Budget unit is *tokens* (via lib.token_estimate.estimate_tokens),
        # not raw characters, so dense numeric tables don't silently
        # overflow the model's context window.
        total_budget = int(config.context_budget_for(model_name) * max(0.1, budget_multiplier))
        # Effective top-k caps for this build (used below in the table/image
        # branches). Phase 3.3 retry path widens these to recover from
        # NOT_FOUND on confident retrievals.
        effective_max_tables = max(
            1, int(round(config.MAX_TABLES_IN_CONTEXT * max(0.5, top_k_multiplier)))
        )
        effective_max_images = max(
            1, int(round(config.MAX_IMAGE_SUMMARIES * max(0.5, top_k_multiplier)))
        )
        ovr = budget_overrides or {}
        table_frac = float(ovr.get("TABLE_BUDGET_FRACTION", config.TABLE_BUDGET_FRACTION))
        text_frac  = float(ovr.get("TEXT_BUDGET_FRACTION",  config.TEXT_BUDGET_FRACTION))
        image_frac = float(ovr.get("IMAGE_BUDGET_FRACTION", config.IMAGE_BUDGET_FRACTION))
        table_budget = int(total_budget * table_frac)
        text_budget  = int(total_budget * text_frac)
        image_budget = int(total_budget * image_frac)

        # Legacy chart-keyword shortcut — only fires when the router didn't
        # already supply overrides, so we don't double-steal budget.
        if budget_overrides is None:
            query_text = ""
            if intent:
                query_text = (intent.get("original_query", "") + " "
                              + " ".join(intent.get("keywords", []))).lower()
            if any(kw in query_text for kw in _CHART_KEYWORDS):
                extra = int(total_budget * 0.20)   # shift 20% to images
                image_budget += extra
                table_budget = max(0, table_budget - extra)

        ranked = rank_evidence(retrieved_pages, intent)

        blocks: list[str] = [_HEADER, ""]
        evidence_used: list[dict[str, Any]] = []

        table_used = 0
        text_used  = 0
        image_used = 0
        was_truncated = False

        for item in ranked:
            ev_type     = item["type"]
            page_num    = item["page_number"]
            source_ref  = item["source_ref"]

            # ── Table ─────────────────────────────────────────────────────────
            if ev_type == "table":
                if table_used >= table_budget:
                    was_truncated = True
                    continue
                # Top-k cap (Phase 3.2): enforce the same MAX_TABLES_IN_CONTEXT
                # cap that ``tables_to_context`` applies, so dropping it via
                # config actually reduces noise here too. Without this, the
                # assembler used to admit up to ``MAX_TABLES_IN_CONTEXT`` =
                # legacy 8 tables before the budget ran out — defeating the
                # config drop. ``was_truncated`` is set so the retry path can
                # fire for genuinely-relevant follow-up answers.
                already_tables = sum(
                    1 for e in evidence_used if e["type"] == "table"
                )
                if already_tables >= effective_max_tables:
                    was_truncated = True
                    continue
                md = table_to_markdown(item["raw"])
                cost = estimate_tokens(md, content_type="table")
                if table_used + cost > table_budget:
                    # Skipping the entire table is a real loss of evidence —
                    # mark for the retry path so a 1.5× budget can fit it.
                    was_truncated = True
                    continue
                blocks.append(f"[{source_ref}]")
                blocks.append(md)
                blocks.append("")
                table_used += cost
                evidence_used.append({
                    "type":        "table",
                    "page_number": page_num,
                    "section":     item["section"],
                    "element":     item["raw"].get("title", "Table"),
                })

            # ── Numeric text / node summary / section text ─────────────────
            elif ev_type in ("numeric_text", "node_summary", "section_text"):
                if text_used >= text_budget:
                    was_truncated = True
                    continue
                content = item["content"]
                # Truncate to per-page limit (still char-based — that's a
                # readability cap, not a budget cap).
                if ev_type == "section_text":
                    content = content[: config.MAX_TEXT_CHARS_PER_PAGE]
                cost = estimate_tokens(content, content_type="text")
                if text_used + cost > text_budget:
                    # Trim to fit remaining budget, but back up to the last
                    # sentence/paragraph boundary in the final 25 % so we
                    # don't slice mid-sentence (which broke citations and
                    # made paragraph answers vague). Falls back to the raw
                    # cut if no boundary is found in the window.
                    if cost == 0:
                        was_truncated = True
                        continue
                    chars_per_token = max(1.0, len(content) / cost)
                    headroom_tokens = max(0, text_budget - text_used)
                    cut = int(headroom_tokens * chars_per_token)
                    trimmed = content[:cut]
                    floor = int(cut * 0.75)
                    boundaries = [
                        trimmed.rfind(s)
                        for s in (". ", ".\n", "\n\n", "; ", "? ", "! ")
                    ]
                    best = max((b for b in boundaries if b >= floor), default=-1)
                    content = trimmed[: best + 1] if best > 0 else trimmed
                    cost = estimate_tokens(content, content_type="text")
                    was_truncated = True
                if not content.strip():
                    continue
                blocks.append(f"[{source_ref}]")
                blocks.append(content)
                blocks.append("")
                text_used += cost
                evidence_used.append({
                    "type":        ev_type,
                    "page_number": page_num,
                    "section":     item["section"],
                    "element":     "Text",
                })

            # ── Image / chart summary ──────────────────────────────────────
            elif ev_type == "image_summary":
                if image_used >= image_budget:
                    was_truncated = True
                    continue
                if len([e for e in evidence_used if e["type"] == "image_summary"]) \
                        >= effective_max_images:
                    # Phase 3.2: tightened MAX_IMAGE_SUMMARIES to 2 means the
                    # third-best chart now gets dropped silently. Mark
                    # truncation so the NOT_FOUND retry can widen the cap.
                    was_truncated = True
                    continue
                # Drop hallucinated / template-echo vision findings before
                # they reach the LLM. This catches: (a) low self-rated
                # confidence, (b) outputs with no concrete data anywhere
                # (the moondream "I copied the prompt template" signature),
                # (c) the specific summary opening phrase moondream emits
                # on every page.
                raw_img = item.get("raw") or {}
                if isinstance(raw_img, dict):
                    if float(raw_img.get("confidence", 0.0) or 0.0) < 0.7:
                        continue
                    has_kvs        = bool(raw_img.get("key_values"))
                    has_categories = bool(raw_img.get("categories"))
                    has_insights   = bool(raw_img.get("insights"))
                    has_ocr        = bool((raw_img.get("ocr_text") or "").strip())
                    if not (has_kvs or has_categories or has_insights or has_ocr):
                        continue
                    summary = (raw_img.get("summary") or "").lstrip()
                    if summary[:60].lower().startswith(
                        ("a pie chart of", "a bar chart of", "an infographic of")
                    ):
                        continue
                content = item["content"]
                cost = estimate_tokens(content, content_type="text")
                if image_used + cost > image_budget:
                    was_truncated = True
                    continue
                blocks.append(f"[{source_ref}]")
                blocks.append(content)
                blocks.append("")
                image_used += cost
                evidence_used.append({
                    "type":        "image_summary",
                    "page_number": page_num,
                    "section":     item["section"],
                    "element":     "Chart/Image",
                })

        if not evidence_used:
            return "", [], was_truncated

        blocks.append(_FOOTER)
        evidence_block = "\n".join(blocks)
        return evidence_block, evidence_used, was_truncated
