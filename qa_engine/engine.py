"""
QAEngine — main orchestrator for the Final QA Engine (Steps 9 + 10).

Pipeline
────────
1. Receive QARequest (or build one from SearchResult + QueryIntent).
2. Enrich retrieved pages from pdf_parser / table_engine / vision_engine output.
3. Assemble evidence block (tables → text → images, budget-managed).
4. Build model-specific prompt (system + user).
5. If evidence is empty → return NOT_FOUND immediately (no LLM call).
6. Call Ollama:
   - stream=True  → yield text chunks, collect for final QAResponse.
   - stream=False → get full answer string.
7. Parse answer + citations → QAResponse.
8. Return QAResponse (or generator for streaming mode).

Full pipeline integration example
──────────────────────────────────
    from query_engine import QueryEngine
    from tree_search import TreeSearcher
    from qa_engine import QAEngine

    query   = "What was Asia revenue growth in 2024?"
    intent  = QueryEngine().analyze(query)
    result  = TreeSearcher().search(intent, "tree_index/output/tree_index.json")
    engine  = QAEngine(model="llama3.2:3b")
    response = engine.answer_from_search_result(
        result.to_dict(), intent.to_dict(),
        pages_dir="pdf_parser/output/",
        tables_dir="table_engine/output/",
    )
    print(response.format_answer())
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Generator
from typing import Any

from qa_engine import config
from qa_engine.context.assembler import ContextAssembler
from qa_engine.context.page_loader import build_retrieved_pages, enrich_page
from qa_engine.llm.ollama_client import OllamaQAClient
from qa_engine.llm.prompts import build_prompt
from qa_engine.models.qa_request import QARequest, RetrievedPage
from qa_engine.models.qa_response import KPIResponse, QAResponse
from qa_engine.processors.answer_parser import not_found_response, parse_answer
from qa_engine.processors.answer_validator import validate_answer
from qa_engine.processors.kpi_answer import answer_kpi_lookup


class QAEngine:
    """Evidence-grounded, hallucination-resistant final answer engine."""

    def __init__(
        self,
        model: str = config.OLLAMA_MODEL,
        host: str = config.OLLAMA_HOST,
        timeout: int = config.OLLAMA_TIMEOUT,
        use_llm: bool = True,
        debug_evidence: bool = False,
    ) -> None:
        self.model    = model
        self.client   = OllamaQAClient(model=model, host=host, timeout=timeout)
        self.assembler = ContextAssembler()
        self.use_llm  = use_llm and self.client.is_available()
        self.debug_evidence = debug_evidence

        if use_llm and not self.use_llm:
            warnings.warn(
                f"[QAEngine] Ollama model '{model}' not available at {host}. "
                "Returning NOT_FOUND for all queries."
            )
        elif self.use_llm:
            # Pre-load the model so the first user-visible call doesn't pay
            # the cold-load cost inside its timeout window.
            self.client.warmup()

    # ── Primary API ────────────────────────────────────────────────────────────

    def answer(
        self,
        request: QARequest,
        stream: bool = False,
        pages_dir: str | None = None,
        tables_dir: str | None = None,
        images_dir: str | None = None,
    ) -> QAResponse | Generator[str, None, None]:
        """Generate a grounded answer from a QARequest.

        Args:
            request:    QARequest with retrieved pages (and optional intent).
            stream:     If True, yield text chunks instead of returning QAResponse.
            pages_dir:  pdf_parser output dir for text enrichment (optional).
            tables_dir: table_engine output dir for table enrichment (optional).
            images_dir: vision_engine output dir for image enrichment (optional).

        Returns:
            QAResponse if stream=False; Generator[str] if stream=True.
            (Streaming callers should use answer_streaming() for the final QAResponse.)
        """
        start_time = time.time()

        # ── Enrich pages from disk if output dirs provided ─────────────────
        if pages_dir or tables_dir or images_dir:
            for page in request.retrieved_pages:
                enrich_page(page, pages_dir, tables_dir, images_dir)

        # ── Assemble evidence ─────────────────────────────────────────────
        search_conf = float(
            (request.search_result or {}).get("confidence", 0.5)
        )
        evidence_block, evidence_used, was_truncated = self.assembler.build(
            request.retrieved_pages,
            intent=request.intent,
            search_result=request.search_result,
            budget_overrides=request.budget_overrides,
            model_name=self.model,
        )

        # Prepend any caller-supplied evidence block (e.g. KPI rows from
        # kpi_engine when query.py routes via ROUTE_KPI). Sits ABOVE the
        # assembled evidence so the model sees structured numbers first.
        if request.prepended_evidence:
            if evidence_block:
                evidence_block = request.prepended_evidence.rstrip() + "\n\n" + evidence_block
            else:
                evidence_block = request.prepended_evidence
            # Treat the prepended block as a single synthetic evidence item so
            # the empty-evidence guard below doesn't fire when KPIs are the
            # only thing we have.
            evidence_used = list(evidence_used) + [{
                "type":        "kpi_quick_reference",
                "page_number": 0,
                "section":     "KPI Quick Reference",
                "element":     "KPI",
            }]

        if self.debug_evidence:
            pages = sorted({e.get("page_number") for e in evidence_used if e.get("page_number")})
            print("\n========== EVIDENCE SENT TO LLM ==========")
            print(f"items={len(evidence_used)}  pages={pages}  block_chars={len(evidence_block)}")
            print("------------------------------------------")
            print(evidence_block)
            print("========== END EVIDENCE ==========\n")

        # ── Empty evidence guard ──────────────────────────────────────────
        if not evidence_used or not self.use_llm:
            # Distinguish "retrieval found nothing" (genuine NOT_FOUND)
            # from "retrieval found nodes but enrich_page produced nothing"
            # (silent failure, almost always a missing pages/tables/images
            # output dir). The second case used to look identical and
            # wasted the user's time chasing a real-data answer that was
            # never going to arrive.
            if (not evidence_used and self.use_llm
                    and request.search_result
                    and request.search_result.get("selected_nodes")):
                node_count = len(request.search_result["selected_nodes"])
                warnings.warn(
                    f"[QAEngine] retrieval returned {node_count} node(s) but "
                    "evidence assembly produced 0 items. Check that "
                    "pages_dir / tables_dir / images_dir exist for the "
                    "active document — answers will degrade to NOT_FOUND.",
                    stacklevel=2,
                )
            resp = not_found_response(
                request.user_query, self.model, evidence_used, start_time
            )
            if stream:
                def _nf_gen() -> Generator[str, None, None]:
                    yield resp.answer
                return _nf_gen()
            return resp

        # ── Build prompt ──────────────────────────────────────────────────
        system_p, user_p = build_prompt(
            query=request.user_query,
            intent=request.intent,
            evidence_block=evidence_block,
            output_mode=request.output_mode,
            model_name=self.model,
        )

        # ── Streaming mode ────────────────────────────────────────────────
        if stream:
            return self._stream_answer(
                request, system_p, user_p,
                evidence_used, search_conf, start_time,
            )

        # ── Non-streaming mode ────────────────────────────────────────────
        raw = self.client.generate(system_p, user_p)
        if self.debug_evidence:
            print("\n========== RAW LLM OUTPUT ==========")
            print(f"len={len(raw)}  empty={not raw.strip()}")
            print("------------------------------------")
            print(raw if raw else "<empty — likely timeout or connection error>")
            print("========== END RAW LLM OUTPUT ==========\n")
        # Empty raw means timeout / connection error / model returned nothing.
        # The retry path below is for "model genuinely said NOT_FOUND on
        # confident retrieval" — retrying after a timeout just wastes another
        # full timeout window with the same prompt.
        llm_call_failed = not raw.strip()
        if llm_call_failed:
            resp = not_found_response(
                request.user_query, self.model, evidence_used, start_time
            )
        else:
            resp = parse_answer(
                raw_text=raw,
                output_mode=request.output_mode,
                evidence_used=evidence_used,
                intent=request.intent,
                search_confidence=search_conf,
                model_name=self.model,
                start_time=start_time,
            )
            resp.query = request.user_query
            resp.evidence_truncated = was_truncated

        # ── Confidence-aware retry on "Not found" ─────────────────────────
        # Retry ONLY when the original assembly was actually truncated —
        # if every page fit in the budget and the model still returned
        # NOT_FOUND, the answer genuinely isn't in the evidence and a
        # second call with a 1.5× budget can't recover anything (just
        # doubles QA latency). Combined with the 0.65 confidence floor
        # in qa_engine/config.py this eliminates ~90% of pointless retries.
        if not llm_call_failed and getattr(resp, "evidence_truncated", False):
            resp = self._maybe_retry_on_not_found(
                request=request,
                initial_response=resp,
                search_conf=search_conf,
                start_time=start_time,
            )

        # ── Hallucination guard ───────────────────────────────────────────
        # Rule-based gates: cited pages, supported numbers, schedule
        # references. Caps confidence on failure so the caller sees the
        # risk; never rejects the answer outright.
        evidence_pages = {
            int(p.page_number) for p in request.retrieved_pages
            if p.page_number
        }
        validate_answer(resp, evidence_pages, evidence_block)
        return resp

    def answer_streaming(
        self,
        request: QARequest,
        pages_dir: str | None = None,
        tables_dir: str | None = None,
        images_dir: str | None = None,
        print_chunks: bool = False,
    ) -> QAResponse:
        """Stream the answer, collecting chunks into a final QAResponse.

        Args:
            request:      QARequest.
            pages_dir:    pdf_parser output dir.
            tables_dir:   table_engine output dir.
            images_dir:   vision_engine output dir.
            print_chunks: If True, print each chunk to stdout as it arrives.

        Returns:
            QAResponse built from the collected streamed text.
        """
        start_time = time.time()
        gen = self.answer(
            request, stream=True,
            pages_dir=pages_dir,
            tables_dir=tables_dir,
            images_dir=images_dir,
        )
        if isinstance(gen, QAResponse):
            return gen

        chunks: list[str] = []
        for chunk in gen:
            if print_chunks:
                print(chunk, end="", flush=True)
            chunks.append(chunk)

        if print_chunks:
            print()  # newline after streaming

        raw = "".join(chunks).strip()
        search_conf = float((request.search_result or {}).get("confidence", 0.5))
        # Evidence already assembled in the generator — re-assemble for parsing.
        _, evidence_used, _ = self.assembler.build(
            request.retrieved_pages,
            intent=request.intent,
            search_result=request.search_result,
            budget_overrides=request.budget_overrides,
            model_name=self.model,
        )
        if not raw:
            return not_found_response(
                request.user_query, self.model, evidence_used, start_time
            )
        resp = parse_answer(
            raw_text=raw,
            output_mode=request.output_mode,
            evidence_used=evidence_used,
            intent=request.intent,
            search_confidence=search_conf,
            model_name=self.model,
            start_time=start_time,
        )
        resp.query = request.user_query
        return resp

    # ── Convenience: build from SearchResult ──────────────────────────────────

    def answer_from_search_result(
        self,
        search_result: dict[str, Any],
        intent: dict[str, Any] | None = None,
        stream: bool = False,
        output_mode: str = "text",
        pages_dir: str | None = None,
        tables_dir: str | None = None,
        images_dir: str | None = None,
        print_chunks: bool = False,
        budget_overrides: dict[str, float] | None = None,
        prepended_evidence: str = "",
        doc_id: str | None = None,
        kpi_published_path: str | None = None,
        kpi_use_mongo: bool = False,
    ) -> QAResponse | KPIResponse:
        """Build a QARequest from a SearchResult dict and answer it.

        Args:
            search_result: SearchResult.to_dict() from tree_search.
            intent:        QueryIntent.to_dict() from query_engine (optional).
            stream:        If True, stream and collect before returning.
            output_mode:   "text" | "json" | "auto".
            pages_dir:     pdf_parser output dir for enrichment.
            tables_dir:    table_engine output dir for enrichment.
            images_dir:    vision_engine output dir for enrichment.
            print_chunks:  Print streamed tokens to stdout (if stream=True).

        Returns:
            QAResponse.
        """
        # ── Sector-aware kpi_lookup fast-path ───────────────────────────────
        # When the QueryEngine router detected a KPI alias + period in the
        # query, the intent dict carries metadata.kpi_lookup. We answer
        # directly from the published KPI store — no LLM, no evidence
        # assembly, no streaming. THIS IS A FAST-PATH OPTIMISATION, not a
        # gate: when the published store is missing / empty / doesn't
        # contain a match, we MUST fall through to the regular LLM +
        # evidence path. Previously the fast-path returned NOT_FOUND
        # without ever consulting the assembled evidence — meaning a query
        # like "Total income FY 2024-25" returned NOT_FOUND even when
        # page 4's dashboard vision output had ₹9,550 crores. The
        # fallback below restores correct behaviour.
        if isinstance(intent, dict) and intent.get("intent") == "kpi_lookup":
            published_path = (
                kpi_published_path
                or "kpi_engine/output/json/kpis_published.json"
            )
            kpi_resp = answer_kpi_lookup(
                query=str(search_result.get("query", "")),
                intent=intent,
                doc_id=doc_id,
                published_path=published_path,
                use_mongo=kpi_use_mongo,
            )
            # When the fast-path found an answer (non not_found with
            # populated rows), return it immediately. Otherwise fall
            # through to the regular evidence-assembly path below.
            if not getattr(kpi_resp, "not_found", False) and getattr(
                kpi_resp, "rows", None
            ):
                return kpi_resp
            # else: fast-path missed → continue to LLM with full evidence.

        # Build skeleton pages from selected_nodes.
        pages = build_retrieved_pages(
            search_result, pages_dir, tables_dir, images_dir
        )
        request = QARequest(
            user_query=search_result.get("query", ""),
            retrieved_pages=pages,
            intent=intent,
            search_result=search_result,
            output_mode=output_mode,
            budget_overrides=budget_overrides,
            prepended_evidence=prepended_evidence,
        )

        if stream:
            return self.answer_streaming(
                request,
                print_chunks=print_chunks,
            )

        result = self.answer(request)
        assert isinstance(result, QAResponse)
        return result

    # ── Block-level evidence path (uses block_index instead of pages_dir) ─────

    def answer_from_blocks(
        self,
        blocks: list[Any],
        intent: dict[str, Any] | None = None,
        query: str | None = None,
        stream: bool = False,
        output_mode: str = "text",
        print_chunks: bool = False,
        budget_overrides: dict[str, float] | None = None,
        prepended_evidence: str = "",
        score_by_page: dict[int, float] | None = None,
    ) -> QAResponse:
        """Answer using pre-retrieved blocks from ``block_index``.

        This bypasses the page-level enrich path entirely — the blocks
        already carry structured content (table cells, chart key-values,
        text lines with word bboxes). The adapter groups them by page,
        projects into ``RetrievedPage`` objects, and reuses every other
        piece of the QA engine (ContextAssembler budget management,
        retry-on-truncation, hallucination guard).

        NO flattening: tables stay in their structured ExtractedTable
        shape and pass through ``table_to_markdown`` in the assembler;
        charts stay in their ImageAnalysis shape.

        Args:
            blocks:         The block_index retriever's output.
            intent:         QueryIntent.to_dict() — optional, but used
                            for chart-keyword budget shifts.
            query:          The user's natural-language query. When
                            None, falls back to
                            ``intent["original_query"]`` if present.
            stream:         If True, stream tokens then collect.
            output_mode:    "text" | "json" | "auto".
            print_chunks:   Print streamed tokens (only if stream).
            budget_overrides: Per-type budget fractions override.
            prepended_evidence: KPI / planner block to inject above evidence.
            score_by_page:  Optional per-page scores. When None, each
                            page's score = max block confidence.
        """
        # Lazy import keeps qa_engine independent of block_index at module
        # load — only fires when the caller actually uses this path.
        from qa_engine.context.block_evidence import (         # noqa: PLC0415
            build_retrieved_pages_from_blocks,
            synthesise_search_result_from_blocks,
        )

        user_query = (query
                      or (intent.get("original_query")
                           if isinstance(intent, dict) else "")
                      or "")
        pages = build_retrieved_pages_from_blocks(
            blocks, score_by_page=score_by_page,
        )
        search_result = synthesise_search_result_from_blocks(
            user_query, blocks,
        )

        request = QARequest(
            user_query        = user_query,
            retrieved_pages   = pages,
            intent            = intent,
            search_result     = search_result,
            output_mode       = output_mode,
            budget_overrides  = budget_overrides,
            prepended_evidence= prepended_evidence,
        )

        if stream:
            return self.answer_streaming(request, print_chunks=print_chunks)

        result = self.answer(request)
        assert isinstance(result, QAResponse)
        return result

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _stream_answer(
        self,
        request: QARequest,
        system_p: str,
        user_p: str,
        evidence_used: list[dict[str, Any]],
        search_conf: float,
        start_time: float,
    ) -> Generator[str, None, None]:
        """Internal generator that yields chunks from Ollama."""
        for chunk in self.client.stream(system_p, user_p):
            yield chunk

    def _maybe_retry_on_not_found(
        self,
        request: QARequest,
        initial_response: QAResponse,
        search_conf: float,
        start_time: float,
    ) -> QAResponse:
        """Retry once with a larger evidence budget if retrieval was confident.

        When the search layer was confident (≥ ``RETRY_ON_NOT_FOUND_CONF_THRESHOLD``)
        but the LLM still returned the not-found sentinel, the most likely
        cause is budget truncation — the answer paragraph fell outside the
        evidence window. One extra LLM call with a 1.5× budget recovers most
        of these cases.
        """
        if not self.use_llm:
            return initial_response
        if search_conf < config.RETRY_ON_NOT_FOUND_CONF_THRESHOLD:
            return initial_response
        if config.NOT_FOUND_PHRASE.lower() not in (initial_response.answer or "").lower():
            return initial_response

        try:
            evidence_block, evidence_used, _ = self.assembler.build(
                request.retrieved_pages,
                intent=request.intent,
                search_result=request.search_result,
                budget_overrides=request.budget_overrides,
                model_name=self.model,
                budget_multiplier=config.RETRY_BUDGET_MULTIPLIER,
                # Phase 3.3: also widen the per-type top-k caps so the
                # third/fourth-best table or chart can join the retry. Without
                # this, a confident retrieval that triggers truncation keeps
                # losing the same items on the retry pass.
                top_k_multiplier=config.RETRY_TOP_K_MULTIPLIER,
            )
            if request.prepended_evidence:
                evidence_block = (
                    request.prepended_evidence.rstrip() + "\n\n" + evidence_block
                    if evidence_block else request.prepended_evidence
                )
            if not evidence_used and not request.prepended_evidence:
                return initial_response

            system_p, user_p = build_prompt(
                query=request.user_query,
                intent=request.intent,
                evidence_block=evidence_block,
                output_mode=request.output_mode,
                model_name=self.model,
            )
            raw = self.client.generate(system_p, user_p)
            if not raw.strip():
                return initial_response

            retry_resp = parse_answer(
                raw_text=raw,
                output_mode=request.output_mode,
                evidence_used=evidence_used,
                intent=request.intent,
                search_confidence=search_conf,
                model_name=self.model,
                start_time=start_time,
            )
            retry_resp.query = request.user_query
            retry_resp.metadata.setdefault("retry_on_not_found", True)
        except Exception as exc:
            warnings.warn(f"[QAEngine] retry-on-not-found failed: {exc}")
            return initial_response

        # Keep whichever response has the higher final confidence.
        if retry_resp.confidence > initial_response.confidence:
            return retry_resp
        return initial_response
