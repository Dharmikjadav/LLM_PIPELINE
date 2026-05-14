# Sector-aware KPI extraction — regression harness

This directory holds the end-to-end acceptance suite for the
sector-aware extraction layer added in steps 1–11 of the upgrade. It
is the **only** test that exercises the pipeline against a real
annual report; every other test is a unit / inline smoke check.

## Files

| File | Purpose |
|---|---|
| `sunpharma_ar2023.json` | Ground-truth tuples for Sun Pharma AR 2022-23. Curated manually from the actual PDF. |
| `runner.py`             | Loads ground truth + emitted rows, computes pass rate, asserts 100% quote-verification. |
| `README.md`             | This file. |

## Pass criteria

A regression run **passes** only when both gates hold:

1. ≥ 80 % of ground-truth tuples match an emitted row within tolerance
   (default 32 / 40).
2. **100 %** of every emitted row has a verified `exact_quote` against
   its source page text. This gate is non-negotiable — the project's
   §3 priority order is `quote-verifiability > sector accuracy >
   relevance > coverage > latency`.

Either gate failing exits the runner with a non-zero status.

## How values are stored

The ground-truth tuples store values in the same units the normalizer
emits, so matching is direct against `KPIRow.value`:

| Type | Storage |
|---|---|
| INR currency | plain INR (multiply Cr by 1e7). E.g. ₹43,886 Cr → `4.39e11` |
| Percent      | the percentage value, e.g. `7.5` for 7.5% |
| Count        | the integer, e.g. `38000` |

Match logic uses a per-tuple `tolerance` (default 0.02 = 2%). Pick a
larger tolerance for KPIs whose published rounding is coarser
(e.g. `tolerance: 0.10` for headcount).

## Calibration workflow

Step 12 ships with **42 tentative tuples** seeded from public summary
figures of Sun Pharma's FY2022-23 annual report. Every tuple is
flagged `"calibration": "tentative"`.

To calibrate:

1. Open the actual PDF.
2. For each tuple, locate the page that publishes the value.
3. Copy a verbatim quote (1-2 short sentences containing the value)
   into `exact_quote`.
4. Update `value` if the public summary figure differs from the
   reported value.
5. Update `page` to the actual page number.
6. Flip `"calibration": "tentative"` → `"calibration": "verified"`.

While calibrating, run:

```bat
python -m tests.regression.runner --allow-tentative -v
```

The `--allow-tentative` flag lets unverified-but-also-unmatched tuples
pass through, so the regression doesn't fail purely because the
ground-truth values are still placeholders.

After every tuple is verified, drop the flag and require strict
matching:

```bat
python -m tests.regression.runner -v
```

## Running the suite

Prerequisites:

* The full pipeline has run on the Sun Pharma PDF and produced
  `output/unified/page_NNN.json` and the various
  `kpi_engine/output/json/*.json` row files.
* No environment variables are required — the runner reads JSON from
  disk only.

```bat
:: Default — uses sunpharma_ar2023.json + standard output paths
python -m tests.regression.runner

:: Custom paths
python -m tests.regression.runner ^
    --ground-truth tests/regression/sunpharma_ar2023.json ^
    --kpi-output   kpi_engine/output ^
    --unified-dir  output/unified ^
    --report-md    /tmp/regression_report.md ^
    --verbose
```

## CI hooks

* Exit code 0 = pass.
* Exit code 1 = pass-rate gate failed.
* Exit code 2 = quote-verification gate failed.
* Exit code 3 = inputs missing.
* Exit code 4 = both gates failed.

The Markdown report (`--report-md`) is suitable for PR comments — the
header `| KPI | Period | Expected | Got | Result |` table renders
cleanly in GitHub.

## Adding a new ground-truth document

1. Save the new ground-truth file alongside this README:
   `<doc_id>.json` (e.g. `cipla_ar2024.json`).
2. Use the same shape as `sunpharma_ar2023.json` — copy `_meta` and
   adapt fields.
3. Run the pipeline against the document; output should land in a
   document-specific directory if you're using `--corpus-dir` mode.
4. Run the runner with `--ground-truth tests/regression/<doc>.json`
   and `--kpi-output <corpus>/<doc_id>/kpis`.
