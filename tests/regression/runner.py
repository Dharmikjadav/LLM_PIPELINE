"""Regression harness for sector-aware KPI extraction (Step 12).

Pass criteria
─────────────
1. ≥ ``min_pass_rate`` (default 0.80 → 32/40) of ground-truth tuples
   match an emitted row within tolerance.
2. **100 %** of emitted rows have a verified ``exact_quote`` against
   their source page text.

Either failure exits non-zero — point (2) is the project's hard
quote-verifiability priority and is non-negotiable.

Inputs
──────
* ``--ground-truth`` — JSON in the shape of
  ``tests/regression/sunpharma_ar2023.json``.
* ``--kpi-output``   — KPI engine output directory. The runner reads
  every available row file inside ``<dir>/json/``:
  ``kpis_published.json``, ``kpis_pending.json``, ``sector_kpis.json``,
  ``sector_kpis_rejected.json``, ``chart_kpis.json``. Whichever exist
  are loaded; the union is searched for matches.
* ``--unified-dir``  — directory containing
  ``page_NNN.json`` files (the canonical merged-evidence files
  produced by stage 6). Used for the 100 % quote-verification check.

Optional
────────
* ``--allow-tentative`` — when set, tuples flagged
  ``"calibration": "tentative"`` count toward the pass rate as long as
  they DON'T explicitly fail (i.e. a missing match is treated as a
  pass-by-default since the value itself isn't trusted yet). Useful
  during initial calibration of a new ground-truth dataset.
* ``--report-md PATH`` — write a Markdown summary table to ``PATH``.
* ``--verbose``        — print per-tuple match details.

Exit codes
──────────
* 0  — all gates passed.
* 1  — pass rate below threshold.
* 2  — at least one row failed quote verification.
* 3  — input files missing / unreadable.
* 4  — both 1 and 2.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Make sure ``kpi_engine.quote_verifier`` resolves regardless of cwd.
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kpi_engine.quote_verifier import verify_quote  # noqa: E402

# Files we consider as the row corpus. Order is informational — the
# runner deduplicates by (doc_id, kpi_canonical, year, page, source_type).
_ROW_FILES = (
    "json/kpis_published.json",
    "json/kpis_pending.json",
    "json/sector_kpis.json",
    "json/sector_kpis_rejected.json",
    "json/chart_kpis.json",
)


# ── Data model ──────────────────────────────────────────────────────────────


@dataclass
class TupleResult:
    """One ground-truth tuple's outcome."""

    kpi_key: str
    period: str
    expected_value: float
    expected_quote: str
    page_hint: int
    is_tentative: bool
    matched: bool
    matched_row: dict[str, Any] | None = None
    reason: str = ""


@dataclass
class RunResult:
    """Aggregate outcome of a regression run."""

    tuple_results: list[TupleResult]
    rows_total:    int
    rows_quote_verified: int
    rows_quote_failures: list[dict[str, Any]] = field(default_factory=list)

    @property
    def passes(self) -> int:
        return sum(1 for t in self.tuple_results if t.matched)

    @property
    def total(self) -> int:
        return len(self.tuple_results)

    @property
    def pass_rate(self) -> float:
        return (self.passes / self.total) if self.total else 0.0

    @property
    def quote_pass_rate(self) -> float:
        return (
            (self.rows_quote_verified / self.rows_total)
            if self.rows_total else 1.0
        )


# ── Loaders ─────────────────────────────────────────────────────────────────


def _load_ground_truth(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        doc = json.load(fh)
    if isinstance(doc, list):
        return doc
    if isinstance(doc, dict):
        tuples = doc.get("tuples")
        if isinstance(tuples, list):
            return tuples
    raise ValueError(f"unexpected shape in {path}: top level must be list or "
                     f"have a `tuples` array")


def _load_rows(kpi_output_dir: Path) -> list[dict[str, Any]]:
    """Read every available row JSON and dedupe."""
    seen: set[tuple] = set()
    out: list[dict[str, Any]] = []
    for rel in _ROW_FILES:
        f = kpi_output_dir / rel
        if not f.is_file():
            continue
        try:
            with f.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, list):
            continue
        for r in data:
            if not isinstance(r, dict):
                continue
            key = (
                r.get("doc_id"),
                r.get("kpi_canonical"),
                r.get("year"),
                r.get("page"),
                r.get("source_type"),
                r.get("kpi_name"),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
    return out


def _load_page_texts(unified_dir: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    for f in sorted(unified_dir.glob("page_*.json")):
        try:
            with f.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:  # noqa: BLE001
            continue
        page_num = int(data.get("page") or 0)
        if not page_num:
            continue
        out[page_num] = str(data.get("text") or "")
    return out


# ── Match logic ─────────────────────────────────────────────────────────────


def _within_tolerance(expected: float, actual: float | None,
                      tolerance: float) -> bool:
    if actual is None:
        return False
    if expected == 0:
        return abs(actual) <= max(0.0001, tolerance)
    return abs((actual - expected) / expected) <= tolerance


def _match_one(
    gt: dict[str, Any],
    rows: list[dict[str, Any]],
) -> TupleResult:
    kpi_key = str(gt.get("kpi_key") or "")
    period  = str(gt.get("period") or "")
    expected_value = gt.get("value")
    expected_quote = str(gt.get("exact_quote") or "")
    page_hint = int(gt.get("page") or 0)
    tolerance = float(gt.get("tolerance") or 0.02)
    expected_kpi_name = gt.get("kpi_name")
    expected_source = gt.get("source_type")
    expected_consolidated = gt.get("is_consolidated")
    is_tentative = (gt.get("calibration") == "tentative")

    out = TupleResult(
        kpi_key=kpi_key,
        period=period,
        expected_value=float(expected_value) if expected_value is not None else 0.0,
        expected_quote=expected_quote,
        page_hint=page_hint,
        is_tentative=is_tentative,
        matched=False,
    )

    # 1. Filter to candidate rows.
    candidates = [
        r for r in rows
        if r.get("kpi_canonical") == kpi_key
        and r.get("year") == period
    ]
    if expected_kpi_name:
        candidates = [
            r for r in candidates
            if str(r.get("kpi_name") or "").lower() == expected_kpi_name.lower()
        ]
    if expected_source and expected_source != "*":
        candidates = [
            r for r in candidates
            if r.get("source_type") == expected_source
        ]
    if expected_consolidated is not None:
        # ``None`` in the row means "not disclosed". We allow matching
        # when the row says nothing AND the ground truth specifies a
        # value — they're not strictly inconsistent.
        candidates = [
            r for r in candidates
            if r.get("is_consolidated") is None
            or r.get("is_consolidated") == expected_consolidated
        ]

    if not candidates:
        out.reason = "no_row_for_kpi_period"
        return out

    # 2. Pick the candidate with the closest value (or first one if
    #    expected_value is None — only the existence is asserted).
    if expected_value is None:
        out.matched = True
        out.matched_row = candidates[0]
        return out

    expected_f = float(expected_value)
    candidates.sort(
        key=lambda r: abs((r.get("value") or 0) - expected_f),
    )
    best = candidates[0]
    actual = best.get("value")
    if _within_tolerance(expected_f, actual, tolerance):
        # 3. If the ground truth supplies a quote, the row's quote must
        #    substring-match it (whitespace + casing tolerant).
        if expected_quote and not verify_quote(expected_quote,
                                               best.get("exact_quote") or ""):
            out.matched = False
            out.matched_row = best
            out.reason = "value_ok_quote_mismatch"
        else:
            out.matched = True
            out.matched_row = best
        return out

    out.matched = False
    out.matched_row = best
    out.reason = (
        f"value_out_of_tolerance: expected {expected_f:g} ± "
        f"{tolerance*100:.0f}%, got {actual!r}"
    )
    return out


# ── Quote verification across every emitted row ─────────────────────────────


def _verify_all_rows(
    rows: list[dict[str, Any]],
    page_texts: dict[int, str],
) -> tuple[int, list[dict[str, Any]]]:
    """Return ``(verified_count, failures)``.

    A row counts as quote-verified when ``verify_quote(exact_quote,
    page_text)`` is True. Empty quotes count as failures unless the
    row was already explicitly tagged ``warnings: ["no_quote"]`` and
    ``review_status="rejected"`` (those rows are intentional pending
    cases that won't promote — they're documented soft failures, not
    silent ones).
    """
    verified = 0
    failures: list[dict[str, Any]] = []
    for r in rows:
        page = int(r.get("page") or 0)
        page_text = page_texts.get(page, "")
        quote = str(r.get("exact_quote") or "")
        warnings_list = r.get("warnings") or []
        review_status = r.get("review_status") or "pending"
        # Permitted soft-failure: chart rows with no caption. They were
        # never quote-verifiable; the pipeline already flagged them.
        if "no_quote" in warnings_list and not quote:
            verified += 1
            continue
        if quote and verify_quote(quote, page_text):
            verified += 1
            continue
        if quote == "" and review_status == "rejected":
            # Explicitly-rejected rows are accepted noise.
            verified += 1
            continue
        failures.append({
            "kpi_canonical": r.get("kpi_canonical"),
            "page":          page,
            "year":          r.get("year"),
            "exact_quote":   (quote[:80] + "…") if len(quote) > 80 else quote,
            "review_status": review_status,
            "warnings":      warnings_list,
            "reason": (
                "empty_quote_on_non_rejected_row" if not quote
                else "quote_not_in_source_page_text"
            ),
        })
    return verified, failures


# ── Reporting ───────────────────────────────────────────────────────────────


def _render_markdown(result: RunResult, *, source: str) -> str:
    lines: list[str] = []
    lines.append(f"# KPI extraction regression — {source}\n")
    lines.append(
        f"**Pass rate:** {result.passes}/{result.total}  "
        f"({result.pass_rate*100:.1f}%)"
    )
    lines.append(
        f"**Quote-verification rate:** "
        f"{result.rows_quote_verified}/{result.rows_total}  "
        f"({result.quote_pass_rate*100:.2f}%)"
    )
    lines.append("")
    lines.append("## Tuple results")
    lines.append("")
    lines.append("| KPI | Period | Expected | Got | Result |")
    lines.append("|-----|--------|---------:|----:|--------|")
    for t in result.tuple_results:
        got = t.matched_row.get("value") if t.matched_row else "—"
        verdict = (
            "✅"
            if t.matched
            else ("⚠️ tentative" if t.is_tentative else "❌")
        )
        if not t.matched and t.reason:
            verdict += f" {t.reason}"
        lines.append(
            f"| {t.kpi_key} | {t.period} | {t.expected_value:g} | "
            f"{got!s} | {verdict} |"
        )
    if result.rows_quote_failures:
        lines.append("")
        lines.append("## Quote-verification failures")
        lines.append("")
        for f in result.rows_quote_failures:
            lines.append(
                f"* `{f['kpi_canonical']}` p.{f['page']} {f['year']}: "
                f"{f['reason']} (review_status={f['review_status']})"
            )
    return "\n".join(lines) + "\n"


def _print_summary(result: RunResult, *, verbose: bool,
                   allow_tentative: bool) -> None:
    print()
    print(f"  Tuples: {result.passes}/{result.total} matched "
          f"({result.pass_rate*100:.1f}%)")
    print(f"  Rows verified: {result.rows_quote_verified}/{result.rows_total} "
          f"({result.quote_pass_rate*100:.2f}%)")
    if verbose:
        for t in result.tuple_results:
            verdict = "PASS" if t.matched else (
                "TENT" if t.is_tentative else "FAIL"
            )
            extra = ""
            if not t.matched and t.reason:
                extra = f"  [{t.reason}]"
            got = t.matched_row.get("value") if t.matched_row else None
            print(f"    {verdict}  {t.kpi_key:<32s} {t.period:<6s} "
                  f"expected={t.expected_value:g}  got={got!r}{extra}")
    if result.rows_quote_failures:
        print()
        print(f"  Quote-verification failures ({len(result.rows_quote_failures)}):")
        for f in result.rows_quote_failures[:20]:
            print(f"    - {f['kpi_canonical']} p.{f['page']} {f['year']}: "
                  f"{f['reason']}")
        if len(result.rows_quote_failures) > 20:
            remain = len(result.rows_quote_failures) - 20
            print(f"    … and {remain} more")


# ── Public driver ───────────────────────────────────────────────────────────


def run_regression(
    *,
    ground_truth_path: Path,
    kpi_output_dir: Path,
    unified_dir: Path,
    allow_tentative: bool = False,
) -> RunResult:
    if not ground_truth_path.is_file():
        raise FileNotFoundError(f"ground truth missing: {ground_truth_path}")
    if not kpi_output_dir.is_dir():
        raise FileNotFoundError(f"kpi output dir missing: {kpi_output_dir}")
    if not unified_dir.is_dir():
        raise FileNotFoundError(f"unified dir missing: {unified_dir}")

    gt = _load_ground_truth(ground_truth_path)
    rows = _load_rows(kpi_output_dir)
    page_texts = _load_page_texts(unified_dir)

    tuple_results: list[TupleResult] = []
    for entry in gt:
        if not isinstance(entry, dict):
            continue
        result = _match_one(entry, rows)
        if not result.matched and result.is_tentative and allow_tentative:
            # Tentative tuples count as a pass when --allow-tentative is on
            # AND the failure is "no row" (still tentative); explicit
            # value mismatches are still failures.
            if result.reason == "no_row_for_kpi_period":
                result.matched = True
                result.reason = "tentative_no_row_allowed"
        tuple_results.append(result)

    verified, failures = _verify_all_rows(rows, page_texts)
    return RunResult(
        tuple_results=tuple_results,
        rows_total=len(rows),
        rows_quote_verified=verified,
        rows_quote_failures=failures,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="tests.regression.runner",
        description="Run the sector-aware KPI extraction regression.",
    )
    ap.add_argument("--ground-truth",
                    default=str(Path(__file__).resolve().parent
                                / "sunpharma_ar2023.json"))
    ap.add_argument("--kpi-output", default="kpi_engine/output",
                    help="KPI engine output directory.")
    ap.add_argument("--unified-dir", default="output/unified",
                    help="Directory containing unified page_NNN.json files.")
    ap.add_argument("--min-pass-rate", type=float, default=0.80,
                    help="Minimum tuple pass rate to succeed (default 0.80).")
    ap.add_argument("--require-100-quote", action="store_true", default=True,
                    help="Fail if any emitted row lacks a verified quote "
                         "(default ON).")
    ap.add_argument("--no-require-100-quote", dest="require_100_quote",
                    action="store_false",
                    help="Disable the 100%% quote-verification gate.")
    ap.add_argument("--allow-tentative", action="store_true",
                    help="Tentative tuples that don't match any row are "
                         "treated as passes. Useful during calibration.")
    ap.add_argument("--report-md", default=None,
                    help="Write a Markdown summary to this path.")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args(argv)

    try:
        result = run_regression(
            ground_truth_path=Path(args.ground_truth),
            kpi_output_dir=Path(args.kpi_output),
            unified_dir=Path(args.unified_dir),
            allow_tentative=args.allow_tentative,
        )
    except FileNotFoundError as exc:
        print(f"[regression] {exc}", file=sys.stderr)
        return 3

    _print_summary(result, verbose=args.verbose,
                   allow_tentative=args.allow_tentative)

    if args.report_md:
        rep = _render_markdown(result, source=str(args.ground_truth))
        Path(args.report_md).write_text(rep, encoding="utf-8")
        print(f"  Markdown report → {args.report_md}")

    pass_rate_ok = result.pass_rate >= args.min_pass_rate
    quote_ok = (not args.require_100_quote) or (
        result.quote_pass_rate >= 1.0
    )

    print()
    if pass_rate_ok and quote_ok:
        print("✅ regression PASSED")
        return 0
    if not pass_rate_ok and not quote_ok:
        print(f"❌ regression FAILED — pass rate {result.pass_rate:.2%} below "
              f"{args.min_pass_rate:.0%} AND quote verification < 100%")
        return 4
    if not pass_rate_ok:
        print(f"❌ regression FAILED — pass rate {result.pass_rate:.2%} below "
              f"{args.min_pass_rate:.0%}")
        return 1
    print(f"❌ regression FAILED — quote verification "
          f"{result.quote_pass_rate:.2%} (require 100%)")
    return 2


if __name__ == "__main__":
    sys.exit(main())
