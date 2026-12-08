# Astro Timing Benchmark

Code, sealed-test results and paper for *A Large-Scale Multi-Tradition Empirical
Evaluation of Astrological Life-Event Timing Systems on Verified Biographical Data*.

Seven classical timing systems from three traditions (Parashari, Jaimini,
Tajika/Varshaphal, KP, Modern Western, Hellenistic, Chinese BaZi) are tested on
31,173 Rodden AA/A birth charts against a matched Shuffled-Chart control and a
demographic Controls-Only baseline. On the sealed test split, 0 of 144
machine-learning experiments pass the pre-specified Go/No-Go gate and 0 of 38
classical rules survive FDR correction.

- Paper: [paper/main.pdf](paper/main.pdf) (source in [paper/main.tex](paper/main.tex))
- Sealed-test results: [results/p5_test/](results/p5_test/)

## What This Repository Contains

- `src/astrosoft_dataset/`: the full pipeline. Astro-Databank ingestion, cohort
  building, Wikidata and Wikipedia event enrichment, split and task
  construction, the ephemeris engines for every tradition, the LightGBM probes
  and the univariate rule tests.
- `tests/`: the unit tests (`python -m pytest`).
- `results/p5_test/`: the aggregate summaries of the sealed test run. They hold
  metrics, confidence intervals and p-values only, with no person-level data.
- `paper/`: the LaTeX source, the compiled PDF, and `generate_artifacts.py`,
  which writes every table and figure from `results/p5_test/`.

## Data Availability

The birth data comes from Astro.com's Astro-Databank. To respect its terms of
use, this repository does not redistribute the scraped pages or the person-level
dataset derived from them. The scraper and every later step are included, so the
dataset can be rebuilt from the source. Generated files go under `data/`, which
is not committed.

## Install

```bash
git clone https://github.com/harshavardhanab/astro-timing-benchmark.git
cd astro-timing-benchmark
python -m venv .venv
source .venv/bin/activate
pip install -e '.[probe]'
playwright install chromium   # only needed for scraping
```

## Rebuild The Paper Tables And PDF

```bash
python paper/generate_artifacts.py   # rewrites paper/tables/ and paper/figures/
cd paper && tectonic main.tex        # or latexmk -pdf main.tex
```

## Scrape More Pages

Start from Astro-Databank's MediaWiki listing:

- <https://www.astro.com/wiki/astro-databank/index.php?title=Special:AllPages>

Example:

```bash
astrosoft-dataset-scrape \
  --start "https://www.astro.com/wiki/astro-databank/index.php?title=Special:AllPages" \
  --outdir data/adb_pages \
  --html-dir data/adb_html \
  --delay 1.0
```

The scraper:

1. Downloads one `Special:AllPages` listing page.
2. Collects article links under the page body.
3. Visits each Astro-Databank article with Playwright and extracts structured fields.
4. Saves the raw HTML for each article.
5. Writes one JSONL batch file per listing page.
6. Follows the `Next page` link and repeats.

Resume behavior is built in. If a batch file already exists, that listing page is skipped unless `--force` is used.

By default, article pages are fetched with Playwright because Astro.com may serve JavaScript challenge pages to plain HTTP clients. You can disable that behavior with `--no-playwright`, though article extraction may fail if Astro blocks requests.

## Rebuild The Aggregate JSONL

```bash
astrosoft-dataset-merge \
  --input-dir data/adb_pages \
  --output data/astro_databank.jsonl
```

By default the merge step deduplicates on article URL, runs sanity checks on every candidate row, and prefers the newest valid source file for each URL.

If a newer duplicate looks malformed or like junk, the merge keeps an older valid copy instead and reports the rejection in the merge summary.

To run the sanity checks without writing the aggregate file:

```bash
astrosoft-dataset-merge \
  --input-dir data/adb_pages \
  --validate-only
```

To control URLs where every candidate row is invalid:

```bash
astrosoft-dataset-merge \
  --input-dir data/adb_pages \
  --invalid-only-urls drop
```

Use `--invalid-only-urls fail` to stop the merge instead of keeping or dropping those URLs.

`data/astro_databank.jsonl` is treated as a generated local artifact and is not committed. If you want a fresh local aggregate from the current `data/adb_pages/` contents, rebuild it with the merge command above.

## Optional R2 Storage

To keep the generated artifacts in your own off-repo storage, use Cloudflare R2 and keep credentials in a local `.env` file copied from `.env.example`.

Recommended artifact layout:

- Final merged dataset: `final/astro_databank.jsonl.zst`
- Intermediate page batches: one compressed object per page file, `intermediate/adb_pages/*.jsonl.zst`
- Raw HTML: tar-sharded archives such as `html/html-0001.tar.zst`
- Metadata: `manifest.json`, `sha256sums.txt`, and `latest.json`

This repo includes an export command that stages and uploads those artifacts:

```bash
cp .env.example .env
# fill in your R2 account ID, access key, secret, bucket, and optional prefix

astrosoft-dataset-r2-export \
  --env-file .env \
  --staging-dir build/r2_export
```

To prepare compressed artifacts locally without uploading:

```bash
astrosoft-dataset-r2-export \
  --env-file .env \
  --prepare-only
```

The export command uses these defaults:

- Final JSONL: `data/astro_databank.jsonl`
- Intermediate JSONL directory: `data/adb_pages`
- Raw HTML directory: `data/adb_html`
- HTML shard target size: roughly 2 GiB of source HTML per `.tar.zst` file
- Compression: `zstd` level 9

The recommended storage strategy is:

- Keep the final dataset as a single `.jsonl.zst`
- Keep intermediate JSONL files as individual `.jsonl.zst` objects for easier selective restores
- Archive HTML into a smaller number of `.tar.zst` shards to avoid managing tens of thousands of tiny objects

## Step 1 Cohort Builder

Run Step 1 against the merged Astro-Databank JSONL. It keeps real people with
the selected Rodden ratings (default `AA` and `A`) and complete birth data,
converts each birth to UTC and decimal coordinates, and writes the cohort that
the Layer 1 and Layer 2 commands read.

```bash
astrosoft-build-cohort \
  --input data/astro_databank.jsonl \
  --output data/enriched/cohort.jsonl \
  --rejected data/enriched/cohort_rejected.jsonl
```

Use `--ratings AA A B` to widen the ratings and `--min-birth-year 0` to remove
the default 1900 floor. `--rejected` defaults to `cohort_rejected.jsonl` beside
`--output`.

Accepted rows carry `person_id`, `adb_url`, `name`, `gender`, `rodden_rating`,
a `birth` object (`local_date`, `local_time`, `tz_raw`, `tz_token_family`,
`utc_offset_seconds`, `utc_iso`, `place_text`, `lat`, `lon`, `qa_flags`) and
`external_ids`. Meridian-style timezones whose meridian is more than one degree
from the birth longitude get the informational `meridian_differs_from_lon`
flag. Rejected rows carry a `reject_reason`, checked in this order:
`rating_not_selected`, `non_human`, `missing_birth_fields`,
`unparseable_timezone`, `unparseable_birth_datetime`, `birth_year_below_floor`,
`unparseable_coordinates`. The command prints the accepted and rejected totals
and the full counts as JSON.

## Layer 2 Wikidata Enrichment

Run Layer 2 against a Step 1 cohort JSONL. It reads `person_id`, `birth.local_date`,
and `external_ids.wikipedia_url` or a top-level `wikipedia_url`. The command seeds
title lookups from any `verified_shard_*.jsonl` files in `build/wiki_verify/`.

```bash
astrosoft-enrich-wikidata \
  --cohort data/enriched/cohort.jsonl \
  --cache data/enriched/cache_wikidata.sqlite \
  --output data/enriched/layer2_wikidata.jsonl \
  --limit 2000
```

Remove `--limit` for the full cohort. Use `--include-related` to fetch relatives
and notable works for additional dated events. The limit counts input rows in
cohort order.

The output has one row per input person, with an identity status, verified
Wikidata ID when available, English Wikipedia sitelink when available, and
dated events. The printed counts include accepted and rejected identities.
Reuse the SQLite file for reruns, or use a fresh cache to refresh Wikimedia
lookups.

## Layer 3 Wikipedia + LLM Extraction

Layer 3 extracts dated events from each person's Wikipedia article and
Astro-Databank biography. It runs in three steps: `prepare` writes the requests,
`run` has a model answer them, and `ingest` checks the answers.

```bash
astrosoft-enrich-wiki-llm prepare \
  --cohort data/enriched/cohort.jsonl \
  --raw data/astro_databank.jsonl \
  --wikidata data/enriched/layer2_wikidata.jsonl \
  --layer1 data/enriched/layer1_adb_events.jsonl \
  --cache data/enriched/cache_wiki_text.sqlite \
  --workdir data/enriched/layer3_work \
  --model deepseek/deepseek-v4.1-flash \
  --ratings AA --birth-years 1920 1995 --require-wikipedia \
  --seed pilot --limit 2000
```

`prepare` fetches the article text (English when Layer 2 found an English page,
otherwise the original language) for people whose Wikipedia identity Layer 2
verified, and writes into the work directory:

- `system_prompt.md`: the extraction instructions
- `review_prompt.md`: the extra instructions for the second reader
- `requests/<id>.txt`: one request per person, or per chunk of a long article
- `manifest.jsonl`: the selected people, the model, the source text sent for
  each, and the ids of their requests and reviews
- `batches/`: the unanswered work as lists for subagent workers (see below)

A request id covers the model name, the extraction prompt and the request
text, and a review id covers the request id and the review prompt. Changing
any of these leaves earlier answers on disk and makes only the affected work
pending again.

```bash
export CMD_API_KEY=...   # or name another variable with --api-key-env
astrosoft-enrich-wiki-llm run \
  --workdir data/enriched/layer3_work \
  --base-url https://api.commandcode.ai/provider/v1 \
  --concurrency 6
```

`run` works with any OpenAI-compatible chat completions endpoint and uses the
model recorded by `prepare`. The first pass writes `responses/<id>.json`; the
second reader then re-reads each source against the first answer and writes
only the missed events to `reviews/<id>.json` (`--passes first` or
`--passes review` runs one of them). It sends temperature 0 and JSON mode,
retries rate limits and server errors, and stores each call's token usage.
An answer cut off by the output limit is never kept: the request's article is
split and each piece is answered separately. A refusal is stored as
`{"blocked": true}`. `run` is resumable; it only calls for work without a file.
Every API response is also appended, exactly as it came, to
`raw/responses/<id>.jsonl` or `raw/reviews/<id>.jsonl`: one line per call, so
cut-off and unusable attempts, the pieces of a split request and the model's
reasoning text (`reasoning_content`, when the endpoint returns it) are all
kept. `--no-raw` turns this off.
Pass `--reasoning-effort` (e.g. `off` or `low`) for models with thinking enabled
by default. Recorded usage includes `cached_tokens` and `reasoning_tokens` when
the endpoint reports them, and repeated rate-limit or quota (`429`/`402`) errors
trigger an automatic early stop so the run can be resumed later.

`prepare` and `run` show a progress bar with the time left, the tokens used and
the failures so far. When the output is not a terminal (a log file), the bar
becomes one plain line every 25 requests. On resuming, the bar counts work
finished by earlier runs as done.

### Unattended runs

`keep_running` runs a command and starts it again whenever it dies:

```bash
python -m astrosoft_dataset.enrichment.keep_running --retry-on failed stopped_rate_limit -- \
  astrosoft-enrich-wiki-llm run --workdir data/enriched/layer3_work \
  --base-url https://api.commandcode.ai/provider/v1 --concurrency 12
```

It restarts after a crash, a kill or a non-zero exit, and also when the counts
the command prints last have a `--retry-on` key above zero. The wait doubles
from `--backoff` (60 s) up to `--max-backoff` (30 min). It gives up after
`--max-attempts` (6) attempts in a row that each ended within
`--healthy-seconds` (10 min), and exits with 3 if the command ran but left work
unfinished. Exit code 2 is never retried: `astrosoft-enrich-wiki-llm` uses it
for bad arguments and for an API key that is missing or refused.

```bash
astrosoft-enrich-wiki-llm ingest \
  --cohort data/enriched/cohort.jsonl \
  --workdir data/enriched/layer3_work \
  --output data/enriched/layer3_wiki_llm.jsonl
```

`ingest` writes one row per cohort member, with status `ok`, `skipped_no_text`,
`failed`, `blocked` or `not_selected`, `reviewed` set when the second reader
has answered, and `usage` when the answers came from the API. A Wikipedia page
that could not be fetched is reported as `fetch_failed` by `prepare`, is retried
on the next run, and until then appears as `failed`.

An event is kept only when its quote is found verbatim in the source block it
names, the quote or a neighbouring sentence states the date, and a
`death_self` year agrees with a death year from Layers 1 and 2. Three
`qa_flags` mark events to filter downstream:

- `computed_date`: the year was calculated from an age or an offset ("two
  years later") and is not in the text; only checked to fall within the
  person's lifetime
- `approximate_date`: the text hedges the year ("around 1965")
- `low_confidence`: the model's confidence is below 0.70

Rejected events go to `layer3_rejected.jsonl` beside the output with the
reason. Pass the output to `astrosoft-merge-events --layer3`.

Without an API, subagent workers can do the model step from the batch lists.
`batches/batch_NNNN.json` lists request ids to answer in `responses/`. After
running `prepare` again, `batches/review_NNNN.json` lists
`{"request": ..., "review": ...}` pairs: the worker reads the request and its
response and writes the missed events to `reviews/<review id>.json`.

## Timeline Assembly

Combine the cohort with whichever layer outputs exist into the final
one-record-per-person timeline file:

```bash
astrosoft-merge-events \
  --cohort data/enriched/cohort.jsonl \
  --layer1 data/enriched/layer1_adb_events.jsonl \
  --layer2 data/enriched/layer2_wikidata.jsonl \
  --output data/enriched/life_events_dataset.jsonl \
  --snapshot-date 2026-12-07
```

Every layer is optional, and a layer produced with `--limit` may cover only the
first cohort rows; missing layers are reported as `not_run` in
`enrichment_status`. Layer files must be in cohort order. Each event gains an
`event_id`, `bhava_tags` with `bhava_mapping_version`, and `age_at_event` with
`age_range`; each person gains `timeline_meta` (`is_deceased`, `observed_until`,
`snapshot_date`). Events that end before the birth date are dropped and events
that start after the death date are flagged `posthumous`. `--snapshot-date` defaults to
today.

The same event reported by several layers is merged into one record: events of
one `dedupe_family` merge when their dates agree (two day-precise dates within
7 days, otherwise the same month; a year-only date needs a matching `entity_key`
or to be the only such pair in that year) and their `entity_key`s do not
conflict. The most precise date wins, `sources` and `evidence` are unioned, and
all `death_self` records collapse into one (flagged `date_conflict` when they
disagree by more than a year). Two events from the same source merge only when
their `entity_key`s match, and `unmapped` events never merge.

Each run also writes `qa_report.json` beside the output (`--qa-report` to move
it) with cohort counts, layer coverage, event breakdowns, the merge rate, the
duplicate people merged on a shared `wikidata_qid`, and anomaly counters. Pass
`--cohort-rejected data/enriched/cohort_rejected.jsonl` to include the cohort
rejection reasons, and `--parquet data/enriched/life_events_dataset.parquet` for
a flat one-row-per-event copy (needs `pip install 'astrosoft-dataset[parquet]'`).

## Record Shape

Each line is a JSON object with fields such as:

- `title`
- `url`
- `html_path`
- `wikipedia_url`
- `wikipedia_candidates`
- `name`
- `birth`
- `biography`
- `relationships`
- `events`
- `source_notes`
- `categories_textual`
- `catlinks`

## Stage 1 Eval Harness And Stage 2 Signal Probe

The probe asks whether
classical 9-Graha chart features predict life-event timing better than the same features
taken from another person's chart (the Shuffled-Chart control).

```bash
pip install -e '.[probe]'   # lightgbm, numpy, pyswisseph, python-dateutil

# 1. Deterministic 70/15/15 splits and shuffled-chart partners
astrosoft-eval-splits \
  --input data/enriched/pilot2000_off/life_events_dataset.pilot2000.jsonl \
  --output data/eval/splits.jsonl

# 2. Task A (contrastive), Task B (5-way localization), Task C (event vs quiet)
astrosoft-eval-build-tasks \
  --timelines data/enriched/pilot2000_off/life_events_dataset.pilot2000.jsonl \
  --splits data/eval/splits.jsonl \
  --outdir data/eval/tasks

# 3. LightGBM probe: real vs shuffled vs controls-only vs age prior
astrosoft-probe-lgbm \
  --timelines data/enriched/pilot2000_off/life_events_dataset.pilot2000.jsonl \
  --tasks-dir data/eval/tasks \
  --engine swisseph \
  --cache data/eval/cache_astro.sqlite \
  --outdir data/probe
```

Step 3 uses the open-source `swisseph` engine by default (the flag is shown for
clarity); it needs only the `probe` extra, nothing else checked out. Outputs are
`data/probe/probe_report.json` (metrics, person-level bootstrap CIs, slices, Go/No-Go
verdict), `shap_top_features.json`, `predictions/` and `models/`. The gate is scored on
`dev`; `test` stays sealed unless `--eval-test` is passed. Decoy and quiet windows sit at
whole-year offsets from the true window so the time of year cannot separate them.

### Ephemeris engines

Select one with `--engine`:

- `swisseph` (default): open-source and self-contained, built on pyswisseph. Textbook
  Parashari/BPHS conventions: Lahiri ayanamsha, whole-sign houses, mean node, D2-D30
  vargas, Parashara Ashtakavarga, Vimshottari dasha, classical dignities, combustion,
  yogas and upagrahas. Vimsopaka is included; Shadbala is not computed. There is no
  proprietary scoring layer, so those feature columns are constant zero.
- `astro_core`: optional private backend, for local parity checks only. It needs a
  private checkout passed via `--astro-core-path` (or `ASTROSOFT_CORE_PATH`) and is not
  needed to reproduce the paper.
- `mock`: deterministic and dependency-free, for CI and smoke runs.

## Notes

- The source is Astro.com Astro-Databank HTML pages. This is not a formal API client.
- The dataset includes both people and mundane events, because Astro-Databank includes both.

## Multi-Tradition Probes And Rule Tests

`astrosoft-probe-traditions` runs the per-tradition probes reported in the paper
and `astrosoft-probe-univariate` runs the 38 classical rule tests. Both take
`--help` for their options.

## License

The code in this repository is released under the [MIT License](LICENSE). It
depends on `pyswisseph`, which wraps the Swiss Ephemeris and is distributed
under the AGPL (or a commercial licence from Astrodienst); check those terms
before redistributing a combined work.
