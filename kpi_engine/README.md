# kpi_engine — Heuristic KPI extractor (Phase 1)

Pulls structured KPI rows out of `pdf_parser` and `table_engine` output and
writes them to JSON. No LLM, no Mongo, no retrieval/QA wiring (those land in
later phases).

## Run it

After `run_pipeline.py` has produced `output/json/page_*.json` and
`table_engine/output/json/tbl_p*_*.json`:

```bat
python -m kpi_engine.run_extractor --pages-dir output --tables-dir table_engine/output --output kpi_engine/output --doc-id sun_pharma_ar_2024_25 --verbose
```

It also runs as part of the main pipeline (`run_pipeline.py --extract-kpis`,
on by default; `--no-kpis` to skip).

## Output

- `kpi_engine/output/json/all_kpis.json` — flat list of every detected row
- `kpi_engine/output/json/by_page/p_<NNN>.json` — one file per page that has any KPI
- `kpi_engine/output/summary.json` — counts per category / source / canonical / year

### Row schema

```json
{
  "doc_id": "sun_pharma_ar_2024_25",
  "page": 142,
  "section": "Regional Revenue",
  "kpi_name": "Asia Revenue Growth",
  "kpi_canonical": "regional_revenue_growth",
  "category": "growth",
  "value_raw": "18%",
  "value": 18.0,
  "unit": "percent",
  "currency": null,
  "year": "2024",
  "context": "Asia business revenue increased by 18%",
  "source_type": "table",
  "table_id": "tbl_142_007",
  "confidence": 0.85
}
```

`value` is the normalised numeric form (Indian crore/lakh and global
million/billion converted to absolute units). `value_raw` keeps the original
string for citation.

## Adding a new KPI

Append a `KPIDefinition` entry to [kpi_engine/catalog.py](catalog.py):

```python
KPIDefinition(
    canonical="new_kpi",
    category="profitability",
    label_aliases=("phrase as it appears in tables",),
    value_shape="percent",
    prose_patterns=(r"my\s+kpi\s+(?:was|of)\s+([\d\.]+)\s*%",),
)
```

`label_aliases` are matched as substrings against table row labels (case-
insensitive). `prose_patterns` must each have ONE capturing group around
the numeric value.

## Limits (Phase 1)

- Heuristics only — recall is bounded by `catalog.py`. False negatives are
  preferred over false positives.
- Empty-cell tolerant; tolerates Camelot's column-splitting noise.
- `source_type: "chart"` slot exists but vision summaries are NOT yet
  parsed (Phase 2 / 3).
- Mongo upsert deferred — the JSON output is the canonical store.
