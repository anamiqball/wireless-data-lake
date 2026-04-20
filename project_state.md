# Project State — Wireless Data Lake (CS 6964)

Local reference document. Written so any future conversation can pick up exactly where we left off without needing to re-read all the code.

---

## What this project is

A Juneau-style data lake management system for experimental wireless datasets collected at the University of Utah campus. The goal is to help researchers *discover* relevant datasets when they have a new dataset and want to find related ones to compare against, reuse for ML training, or use for context.

The system is built in 4 phases:
1. **Registry** — catalog what datasets exist and what's in them
2. **Canonicalization** — normalize all datasets into a common schema
3. **Search** — given a query dataset, find similar ones (3 intents: schema similarity, joinability, config similarity)
4. **ML Ranking** — learn to rank search results better using weak supervision labels

**Team:** Anam Iqbal + Anirudh Kamath
**Course deadline:** ~April 28, 2026
**Working directory:** `/Users/anam/Documents/Spring26/data_mgmt/project/`
**GitHub:** `github.com/anamiqball/wireless-data-lake`

---

## Dataset inventory

Raw data lives in `CS 6964 data dump-selected/` (gitignored, downloaded from ubox).

| Run ID | Folder | Tool | Operator | Scenario | Files |
|--------|--------|------|----------|----------|-------|
| nemo_vz_nov4 | nemo_nov4/ | Keysight Nemo | Verizon | Drive around WEB building | metrics CSV, GPS CSV |
| nemo_vz_jan30 | nemo_jan30/ | Keysight Nemo | Verizon | Drive campus circulator | metrics CSV, GPS CSV, RRC TXT, iperf log |
| nemo_vz_feb4 | nemo_feb4/ | Keysight Nemo | Verizon | Drive campus circulator | metrics CSV, GPX, RRC TXT |
| nemo_vz_feb28 | nemo_feb28/ | Keysight Nemo | Verizon | Walk campus | metrics CSV, GPX, RRC TXT, iperf log |
| sigcap_vz_feb27 | sigcap_data/ | SigCap Android | Verizon | Drive campus | metrics CSV |
| sigcap_vz_feb28 | sigcap_data/ | SigCap Android | Verizon | Cycle campus | metrics CSV |
| gnettrack_tm_dec25 | gnettrackpro_tmobile_dec2/ | GNetTrack Pro Android | T-Mobile | Walk campus | 2 TSV files (Dec 2 + Dec 4) |
| quectel_campus | Quectel/ | Quectel modem | multi | Static campus scan | 2 large CSVs |
| viavi_cbrs_oct22 | viavi_october/ | Viavi CA5000 | CBRS | Drive campus spectrum | metrics CSV, GPS CSV, GPX |
| viavi_5gnr_sep26 | viavi_september/ | Viavi CA5000 | unknown | Static 5GNR scan | 2 metrics CSVs, 2 GPX files |

---

## File structure

```
project/
├── registry/
│   ├── seed.json          # hand-authored semantic metadata (10 runs)
│   ├── scanner.py         # reads seed.json, extracts structural metadata, writes registry.json
│   └── registry.json      # generated output (gitignored, recreate with scanner.py)
├── canonical/
│   └── {run_id}/
│       ├── metrics_long.parquet   # one row per (timestamp, cell) observation
│       ├── events.parquet         # one row per discrete event (not all runs)
│       └── summary.json           # pre-computed per-run aggregate
├── canonicalize.py        # produces the canonical parquets from raw data
├── summarize.py           # produces summary.json files + run_summaries table in DB
├── load_db.py             # loads all canonical artifacts into lake.db
├── lake.db                # DuckDB database (4 tables: runs, metrics_long, events, run_summaries)
├── requirements.txt       # pandas>=2.0, pyarrow>=14.0, duckdb>=1.0
├── dev_notes.md           # local change log (gitignored)
└── project_state.md       # this file (gitignored)
```

**Pipeline order:**
```bash
python3 registry/scanner.py    # step 1: generate registry.json
python3 canonicalize.py        # step 2: generate parquets
python3 summarize.py           # step 3: generate summary.json + run_summaries in DB
python3 load_db.py             # step 4: (re)load everything into lake.db
```

---

## Phase 1 — Registry

### seed.json

Hand-written JSON file with one entry per run. Each entry has:
- `run_id` — unique identifier string
- `source_tool` — which measurement tool produced it (nemo, sigcap, gnettrack_pro, quectel, viavi_ca5000)
- `operator` — which carrier's SIM was in use (verizon, tmobile, cbrs, multi, unknown)
- `platform` — always "field" for our data
- `mobility` — mobile or static
- `scenario` — human description of what was happening (drive_circulator, walk_campus, etc.)
- `description` — long text describing the run
- `date` — collection date as YYYY-MM-DD string
- `network_tech` — list of technologies observed (["LTE"], ["LTE","NR"], ["NR"])
- `has_gps` — boolean, does this run have GPS coordinates
- `has_events` — boolean, does this run have discrete events (handovers, RRC messages)
- `base_path` — path to the raw data folder relative to project root
- `files` — dict mapping role names to filenames (e.g. "metrics": "somefile.csv", "gps": "gps.csv")
- `viavi_mode` — only for Viavi runs: "cbrs" or "5gnr" (tells the canonicalizer which parser to use)

### scanner.py

Reads seed.json, opens each raw file, extracts structural metadata (what columns does it have, how many rows, what time range), and writes the combined result to registry.json.

**Key functions:**

`_parse_series(series)` — tries to parse a pandas Series of strings as datetimes. First tries the GNetTrack format (`2025.12.02_14.15.19`), then falls back to general pandas parsing. Before general parsing, strips timezone name tokens like MDT/MST/UTC that confuse pandas.

`_try_parse_times(series, seed_date)` — if the strings look like time-only (`18:06:42`), prepends the seed_date to get a full datetime. Returns (min_timestamp, max_timestamp) as ISO strings.

`get_time_range(df, seed_date)` — looks for a timestamp column in the DataFrame. Viavi has separate Date + Time columns so combines them first. For everything else, tries a list of known column names in order.

`scan_csv(filepath, seed_date, sep)` — reads a CSV (or TSV if sep="\t"), extracts column names, row count, time range, file size.

`scan_rrc_txt(filepath)` — Nemo RRC files are not CSVs. They're semi-structured text where each message block has a line like `Time:   18:06:44.190`. Uses regex to find all these lines and counts them.

`scan_gpx(filepath)` — GPX is an XML format. Parses it to find track points and time elements.

`scan_iperf_log(filepath)` — iperf logs are unstructured text. Just records file size.

`scan_file(role, filename, base_path, seed_date)` — routes to the right scanner based on file extension and role.

`main()` — iterates over all runs in seed.json, calls scan_file for each file in each run, merges the structural metadata with the seed metadata, writes registry.json.

**Known quirks:**
- Nemo CSVs have time-only `Time` column (HH:MM:SS.mmm) — scanner prepends seed date
- GNetTrack TXT is tab-separated with timestamp format `%Y.%m.%d_%H.%M.%S`
- Viavi CSVs have separate Date + Time columns; date values are sometimes quoted
- RRC TXT files: returns time-only strings (no date in those files)
- Quectel files are huge (544MB + 738MB, 4M+ rows each) — normal, takes a few seconds to scan

---

## Phase 2 — Canonicalization

### Canonical schemas

**metrics_long** (one row per cell observation at one timestamp):
```
run_id        — which run this row came from
timestamp     — when the measurement was taken
latitude      — GPS latitude (NaN if no GPS for this run)
longitude     — GPS longitude
pci           — Physical Cell Identity (unique ID of the cell tower antenna)
cell_role     — "serving", "secondary", or "neighbor"
network_tech  — "LTE", "NR", "3G", or "2G"
band          — frequency band as string (e.g. "66", "n77", "48")
arfcn         — specific channel number within the band
rsrp          — Reference Signal Received Power in dBm (signal strength, range ~-140 to -44)
rsrq          — Reference Signal Received Quality in dB (signal quality)
sinr          — Signal to Interference+Noise Ratio in dB
```

**events** (one row per discrete event):
```
run_id        — which run
timestamp     — when it happened
event_type    — "handover", "rrc_message"
description   — details (handover subtype, or RRC message name)
```

### canonicalize.py — shared helpers

**`col(df, name)`** — returns `df[name]` if that column exists, otherwise returns a Series of NaN with the same index. Used everywhere to handle optional columns without crashing with KeyError.

**`parse_ts(series, seed_date)`** — converts a Series of strings to pandas Timestamps. Two things it handles:
1. Time-only strings like `18:06:42.889` — prepends seed_date to make them full datetimes
2. Trailing timezone tokens like `MDT` or `MST` — strips them before parsing because pandas gets confused by named timezone abbreviations

**`strip_tz(series)`** — if a datetime Series has timezone info attached, removes it (makes it naive/timezone-unaware). Needed for SigCap and Viavi whose timestamps come out timezone-aware.

**`enforce_schema(df, cols)`** — final cleanup before writing parquet:
- Adds any missing canonical columns as NaN
- Coerces numeric columns to float (handles cases where Nemo packs multiple values in one string cell)
- Normalizes `band` as a string (because some tools give integer band numbers like 48 and others give strings like "n77")
- Returns only the canonical columns in the correct order

**`nemo_extract(series, col_name)`** — Nemo has two CSV export formats depending on version:
- Clean format (nov4): column just contains a float like `-75.0`
- Packed format (jan30/feb4/feb28): column contains a string like `RSRP (LTE pcell):-75.0 RSRP (LTE detected):-80.1`

First tries direct numeric conversion. If that gives all NaN, falls back to regex extraction using the column name as a key to find the value in the packed string. This is also why we use `nemo_extract()` as the presence mask (not `notna()`) — in Nemo, non-measurement rows have `""` (empty string), not NaN, so `notna()` would pass them through but `pd.to_numeric` would then coerce them to NaN silently.

**`_parse_gpx(filepath, seed_date)`** — parses a GPX XML file into a DataFrame with `_gps_ts, Latitude, Longitude` columns. Two important details:
1. Uses explicit `if time_el is None` check (not `or`) because Python's ElementTree treats XML elements with no child elements as falsy — a leaf node containing only text evaluates to False in a boolean context, so `pt.find(ns_tag) or pt.find(tag)` would silently discard the found element
2. GPX timestamps are UTC (ending in Z), but Nemo timestamps are naive local Mountain Time — converts UTC to Mountain Time before returning so the `merge_asof` timestamp join works correctly

**`_nemo_attach_gps(df, run)`** — attaches latitude/longitude to the Nemo metrics DataFrame. Priority:
1. GPS CSV file (`file_metadata["gps"]`) — nov4 and jan30 have this
2. GPX file (`file_metadata["gps_gpx"]`) — feb4 and feb28 only have this
3. If neither: all lat/lon = NaN

Join method: `pd.merge_asof` with 10-second tolerance and `direction="nearest"` — matches each metrics row to the nearest GPS point in time within 10 seconds.

**`_validate(run, metrics_df, events_df)`** — runs after each run is canonicalized and prints warnings if something looks wrong:
- If >50% of timestamps are null → timestamp parsing probably failed
- If `has_gps=true` in registry but <10% of rows have lat/lon → GPS attachment failed
- If `has_events=true` in registry but no events produced → events parser produced nothing

All 10 current runs pass with no warnings.

### canonicalize.py — per-tool functions

**Nemo (`canonicalize_nemo_metrics`)**

Nemo is the most complex tool because it reports multiple cells per row: a primary serving cell (pcell), an optional secondary LTE cell (scell), and an optional NR secondary cell. The function iterates over three `cell_definitions` tuples, each specifying which columns map to which canonical fields for that cell type. For each cell type, it uses `nemo_extract()` to get the RSRP values, masks to only the rows where RSRP is non-null (meaning that cell type was active), and builds a sub-DataFrame. The three sub-DataFrames are concatenated — this is how one raw Nemo row can become up to 3 rows in metrics_long (one per active cell).

**Nemo events (`canonicalize_nemo_events`)**

RRC TXT files look like this:
```
Time:   18:06:44.190

RrcConnectionReconfiguration    ...lots of hex...
```
Regex pattern: `Time:\s+([\d:.]+)\s*\n+([A-Za-z][A-Za-z0-9_\-]+)`
Captures the time string and the message type name on the next non-blank line. All events get `event_type = "rrc_message"` and the description is the raw RRC message type name like `RrcConnectionReconfiguration`.

**SigCap (`canonicalize_sigcap`)**

Mostly straightforward column mapping. One quirk: the `lte-rssi/nr-sinr` column contains RSSI for LTE rows and SINR for NR rows. We only assign it to the `sinr` canonical column for rows where `lte/nr` starts with "nr" — using `.where(df["lte/nr"].str.lower().str.startswith("nr"))`. For LTE rows this column is left as NaN in `sinr`.

**SigCap events (`canonicalize_sigcap_events`)** — written by Anirudh, fixed by us

SigCap has no explicit events column. Handovers are inferred from the serving cell changing: filters to only serving cell rows, checks row-by-row whether PCI changed, whether frequency changed, or both. Three event subtypes:
- `intra_frequency_handover` — PCI changed, same frequency (moved to different tower on same channel)
- `inter_frequency_handover` — frequency changed, same PCI (carrier changed, same tower)
- `inter_frequency_inter_cell_handover` — both changed

Rows where nothing changed get `"none"` and are filtered out before returning. Returns None if no events found.

Important: uses `.copy()` after slicing to avoid pandas `SettingWithCopyWarning`.

**GNetTrack (`canonicalize_gnettrack_metrics`)**

GNetTrack exports tab-separated files. Has two files in the run (Dec 2 and Dec 4), both read and concatenated. Column mapping: `Level→rsrp`, `Qual→rsrq`, `SNR→sinr`, `BAND→band`, `ARFCN→arfcn`. PCI is hardcoded to NaN because GNetTrack Pro doesn't expose PCI for the serving cell. Tech values like "5G NSA", "4G" are mapped to "NR", "LTE" via `GNETTRACK_TECH_MAP`.

**GNetTrack events (`canonicalize_gnettrack_events`)**

GNetTrack embeds events inline in the metrics file via an `EVENT` column. Values like `HO SUCCESS`, `HO FAILURE`, `HO ATTEMPT`. `LOG START` is a logging artifact (not a real event) and is filtered out. The `EVENTDETAILS` column provides extra context and is appended to the description.

**Quectel (`canonicalize_quectel`)**

Static passive scanner — sees all cell towers in range, not just the one you're connected to. So `cell_role = "neighbor"` for all rows. No GPS available. `NR5G` in the Type column mapped to `NR`. RSRP filtered to `(-160, -20)` dBm because the raw data contains physically impossible values like -308 dBm (sensor artifacts or encoding errors).

**Viavi CBRS (`canonicalize_viavi_cbrs`)**

CBRS = Citizens Broadband Radio Service, Band 48. The Viavi CA5000 spectrum analyzer doesn't have GPS lock during measurement, so GPS is merged from a companion CSV file logged on an Android device simultaneously. Same `merge_asof` approach as Nemo. `band` is hardcoded to `48` (integer), which `enforce_schema` normalizes to the string `"48"`.

**Viavi 5GNR (`canonicalize_viavi_5gnr`)**

Two static measurement locations (MEB and Wasatch buildings). No GPS in scanner output (Lat/Lon columns contain `"---"`). Band hardcoded to `"n77"`. RSRQ and SINR are NaN (the CA5000 doesn't report them for NR). RSRP comes from the `S-SS RSRP (dBm)` column.

**Dispatcher (`canonicalize_run`)**

Routes each run to the correct set of canonicalizer functions based on `source_tool`. For Viavi, uses `run.get("viavi_mode")` (from seed.json) to choose between CBRS and 5GNR — previously this was hardcoded as `if run["run_id"] == "viavi_cbrs_oct22"` which would break any new Viavi run. After canonicalization, calls `_validate()` to check for obvious problems.

---

## Phase 2b — DuckDB (load_db.py)

Reads all canonical artifacts and loads them into `lake.db` (a single DuckDB file). Four tables:

**`runs`** (10 rows) — one row per run, from registry.json. Contains semantic metadata: run_id, source_tool, operator, platform, mobility, scenario, date, network_tech (comma-joined string), has_gps, has_events, description.

**`metrics_long`** (~11M rows) — all runs' metrics_long.parquet files concatenated. One row per (timestamp, cell) observation. 12 columns as described above.

**`events`** (~4,841 rows) — all runs' events.parquet files concatenated (6 runs have events). One row per discrete event.

**`run_summaries`** (10 rows) — loaded from summary.json files (see below).

`load_parquets(table_name, con)` — generic function that scans `canonical/*/` for parquet files of the given name, reads them all into DataFrames, concatenates, drops+recreates the table.

`load_runs(con)` — reads registry.json, builds a list of flat dicts, loads as the `runs` table.

`load_summaries(con)` — reads `canonical/*/summary.json` files, parses them, loads as `run_summaries` table. This ensures a full `python3 load_db.py` rebuild picks up summaries without needing a separate summarize.py re-run.

---

## Phase 3 prep — Summarization (summarize.py)

Pre-computes one row of aggregate features per run and stores them in two places: `canonical/{run_id}/summary.json` (the source of truth, committed to git) and the `run_summaries` DuckDB table (derived from the JSONs).

**Why summaries are needed:** Search needs to compare runs to each other. Without summaries, you'd have to aggregate 11M rows of metrics_long every time a search query runs. With summaries, search operates on 10 rows.

**`_jlist(values)`** — converts any iterable to a sorted JSON array string. Filters out all forms of missing values (pd.NA, np.nan, the string "nan", the string "<NA>"). This is necessary because pandas nullable columns produce all four of these depending on dtype and how the parquet was written. Example output: `'["LTE", "NR"]'` or `'[]'`.

**`_cov(series)`** — returns the fraction of non-null values in a Series (0.0 to 1.0). Used for all metric columns to produce `cov_*` fields.

**`summarize_run(run)`** — the main computation. Loads the run's parquets, computes ~30 fields:

*Identity:* run_id, source_tool, operator, mobility, scenario, date (from registry)

*Tech coverage:* `network_techs` (JSON list of unique tech values seen), `has_lte`, `has_nr` (booleans), `bands` (JSON list of unique band values), `arfcn_count` (count of unique ARFCNs — stored as count not list because Quectel sees hundreds), `cell_roles` (JSON list of serving/secondary/neighbor)

*Size and time:* `row_count_metrics`, `time_start`, `time_end`, `duration_min`

*GPS and geography:* `gps_coverage_pct` (fraction of rows with non-null lat/lon), `geo_centroid_lat/lon` (mean of all GPS points), `geo_lat_min/max`, `geo_lon_min/max` (bounding box). All null for runs with no GPS.

*Signal quality:* `rsrp_mean`, `rsrp_p10`, `rsrp_p90` (10th and 90th percentile — characterize signal environment)

*Column coverage:* `cov_rsrp`, `cov_rsrq`, `cov_sinr`, `cov_pci`, `cov_arfcn`, `cov_band` — fraction of rows where each column is non-null. This becomes a feature vector for schema similarity search: two runs with similar coverage profiles have similar data richness.

*Events:* `has_events`, `row_count_events`, `event_types` (JSON list), `handover_count`, `rrc_message_count`, `handover_subtypes` (JSON list of unique handover description values)

**List fields stored as JSON strings** — DuckDB's native LIST type causes type mismatch errors when loading via pandas DataFrames with mixed nullability. JSON strings are simpler and queryable with `LIKE '%"NR"%'` or DuckDB's `json_extract`.

---

## Known data quirks

| Run | Quirk |
|-----|-------|
| nemo_vz_nov4 | Clean-float Nemo format — band column is empty (no band names in that export). cov_pci=1.0 because PCI is a plain column. |
| nemo_vz_jan30/feb4/feb28 | Packed-string Nemo format — `"RSRP (LTE pcell):-84.0 ..."`. cov_pci very low because only pcell serving rows have PCI extractable. |
| nemo_vz_feb4/feb28 | GPX-only GPS. GPX times are UTC, Nemo times are local Mountain Time — converted in `_parse_gpx`. |
| gnettrack_tm_dec25 | Two files spanning Dec 2 and Dec 4 — duration_min in summary shows ~2582 min (~43 hrs), which is the span between the two sessions, not actual measurement time. |
| quectel_campus | Two sessions spanning Jan 2024 to Mar 2025 — duration_min ~449 days. Static scanner, no GPS. 11M rows dominates metrics_long. RSRP filtered to (-160,-20) dBm to remove artifact values. |
| sigcap_vz_feb27/feb28 | cov_sinr very low (~0.08) because SINR only filled for NR rows. cov_pci ~0.9 because PCI is available for all serving/neighbor cell rows. |
| viavi_cbrs_oct22 | Band 48 hardcoded. GPS from companion Android CSV merged via merge_asof. cov_rsrp=0.66 because scanner sometimes reports no signal on some channels. |
| viavi_5gnr_sep26 | Two static scan locations (MEB + Wasatch) concatenated into one run. No GPS. cov_rsrp=0.12 because the S-SS RSRP column is only populated for SSB beam rows. |

---

## What's next (implementation plan)

### Step 3 — Nemo RRC event reclassification (½–1 day)
Currently all Nemo events have `event_type = "rrc_message"` and the description is the raw RRC message type name. Need to map these to higher-level categories so they're comparable to the SigCap/GNetTrack handover events.

Mapping logic: scan the description string for known patterns:
- `RrcConnectionReconfiguration` + contains mobility → `handover`
- `RrcConnectionReconfiguration` without mobility → `reconfiguration`
- `MeasurementReport` → `measurement`
- `RrcConnectionSetup`, `RrcConnectionSetupComplete` → `connection_setup`
- `RrcConnectionRelease` → `connection_release`
- `SystemInformationBlock*`, `MasterInformationBlock` → `system_info`
- Everything else → `rrc_other`

After this, the `handover_subtypes` field in run_summaries will be more meaningful for Nemo runs, and event-based search will be able to compare Nemo, SigCap, and GNetTrack handovers on the same axis.

### Step 4 — Search prototype (3–4 days)
Three search functions, each takes a `query_run_id` and returns ranked list of other run_ids with scores.

**Schema similarity** — compare `cov_*` column coverage vectors using cosine similarity. Runs with similar data richness profiles are schema-similar.

**Joinability** — score based on temporal overlap (do the time ranges intersect?) + geographic overlap (do the GPS bounding boxes intersect?). Only meaningful for runs with GPS and overlapping time periods.

**Config similarity** — vector over `network_techs`, `bands`, `mobility`, `operator`, `scenario`, `has_events`, `handover_subtypes`. Use Jaccard similarity for list fields, exact match for categorical fields.

Combine into a weighted sum → top-k results.

### Step 5 — ML ranker (3–4 days)
Feature vector per (query_run, candidate_run) pair derived from run_summaries differences/overlaps. Weak supervision labels: positives = same scenario + different operator or date; negatives = different scenario + different mobility + different tech. Train logistic regression. Evaluate with MRR over 5 benchmark questions.

### Step 6 — Evaluation + writeup (Apr 15–28)
5 benchmark queries, MRR for schema-only baseline vs config similarity vs ML ranker vs random. Final writeup.

---

## Git state

Pending commit (staged but not yet committed):
- canonicalize.py — viavi_mode fix, _validate() function, GPX GPS fix, sigcap events fixes
- load_db.py — added load_summaries()
- registry/seed.json — added viavi_mode field
- registry/scanner.py — comments stripped
- summarize.py — new file
- canonical/*/summary.json — 10 new files
- canonical/nemo_vz_feb4/metrics_long.parquet — updated with GPS
- canonical/nemo_vz_feb28/metrics_long.parquet — updated with GPS
- canonical/sigcap_vz_feb27/events.parquet — new file
- canonical/sigcap_vz_feb28/events.parquet — new file
- lake.db — updated
- .gitignore — added dev_notes.md
