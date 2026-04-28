#!/usr/bin/env python3

import json
from pathlib import Path

import duckdb
import pandas as pd

PROJECT_ROOT  = Path(__file__).parent
CANONICAL_DIR = PROJECT_ROOT / "canonical"
REGISTRY_PATH = PROJECT_ROOT / "registry" / "registry.json"
DB_PATH       = PROJECT_ROOT / "lake.db"


def _jlist(values) -> str:
    cleaned = sorted(
        str(v) for v in values
        if pd.notna(v) and str(v).strip() not in ("", "nan", "<NA>")
    )
    return json.dumps(cleaned)


def _cov(series: pd.Series) -> float:
    return round(float(series.notna().mean()), 4)


def summarize_run(run: dict) -> dict:
    run_id       = run["run_id"]
    metrics_path = CANONICAL_DIR / run_id / "metrics_long.parquet"
    events_path  = CANONICAL_DIR / run_id / "events.parquet"

    if not metrics_path.exists():
        return None

    m = pd.read_parquet(metrics_path)
    e = pd.read_parquet(events_path) if events_path.exists() else None

    techs     = sorted(m["network_tech"].dropna().unique().tolist())
    gps       = m[["latitude", "longitude"]].dropna()
    gps_pct   = len(gps) / len(m) if len(m) > 0 else 0.0
    ts_valid  = m["timestamp"].dropna()
    rsrp      = m["rsrp"].dropna()

    time_start   = ts_valid.min().isoformat() if not ts_valid.empty else None
    time_end     = ts_valid.max().isoformat() if not ts_valid.empty else None
    duration_min = round((ts_valid.max() - ts_valid.min()).total_seconds() / 60, 2) \
                   if len(ts_valid) > 1 else None

    return {
        "run_id":             run_id,
        "source_tool":        run["source_tool"],
        "operator":           run["operator"],
        "mobility":           run["mobility"],
        "scenario":           run["scenario"],
        "date":               run["date"],
        "network_techs":      _jlist(techs),
        "has_lte":            any(["lte" in [x.lower() for x in techs]]),
        "has_nr":             any(["nr" in [x.lower() for x in techs]]),
        "bands":              _jlist(m["band"].dropna().unique()),
        "arfcns":              _jlist(m["arfcn"].dropna().unique()),
        "arfcn_count":        int(m["arfcn"].dropna().nunique()),
        "cell_roles":         _jlist(m["cell_role"].dropna().unique()),
        "row_count_metrics":  len(m),
        "time_start":         time_start,
        "time_end":           time_end,
        "duration_min":       duration_min,
        "gps_coverage_pct":   round(gps_pct, 4),
        "geo_centroid_lat":   round(float(gps["latitude"].mean()), 6)  if not gps.empty else None,
        "geo_centroid_lon":   round(float(gps["longitude"].mean()), 6) if not gps.empty else None,
        "geo_lat_min":        round(float(gps["latitude"].min()), 6)   if not gps.empty else None,
        "geo_lat_max":        round(float(gps["latitude"].max()), 6)   if not gps.empty else None,
        "geo_lon_min":        round(float(gps["longitude"].min()), 6)  if not gps.empty else None,
        "geo_lon_max":        round(float(gps["longitude"].max()), 6)  if not gps.empty else None,
        "rsrp_mean":          round(float(rsrp.mean()), 2)             if not rsrp.empty else None,
        "rsrp_p10":           round(float(rsrp.quantile(0.10)), 2)     if not rsrp.empty else None,
        "rsrp_p90":           round(float(rsrp.quantile(0.90)), 2)     if not rsrp.empty else None,
        "cov_rsrp":           _cov(m["rsrp"]),
        "cov_rsrq":           _cov(m["rsrq"]),
        "cov_sinr":           _cov(m["sinr"]),
        "cov_pci":            _cov(m["pci"]),
        "cov_arfcn":          _cov(m["arfcn"]),
        "cov_band":           _cov(m["band"]),
        "has_events":         e is not None,
        "row_count_events":   len(e) if e is not None else 0,
        "event_types":        _jlist(e["event_type"].unique())                                if e is not None else "[]",
        "handover_count":     int((e["event_type"] == "handover").sum())                      if e is not None else 0,
        "rrc_message_count":  int((e["event_type"] == "rrc_message").sum())                   if e is not None else 0,
        "handover_subtypes":  _jlist(e.loc[e["event_type"] == "handover", "description"].unique()) if e is not None else "[]",
    }


def load_to_db(summaries: list):
    df = pd.DataFrame(summaries)
    con = duckdb.connect(str(DB_PATH))
    con.execute("DROP TABLE IF EXISTS run_summaries")
    con.execute("CREATE TABLE run_summaries AS SELECT * FROM df")
    con.close()


def main():
    with open(REGISTRY_PATH) as f:
        registry = json.load(f)

    summaries = []
    for run in registry["runs"]:
        print(f"  {run['run_id']}", end=" ... ", flush=True)
        s = summarize_run(run)
        if s is None:
            print("no parquet, skipping")
            continue
        out_path = CANONICAL_DIR / run["run_id"] / "summary.json"
        out_path.write_text(json.dumps(s, indent=2, default=str))
        summaries.append(s)
        print("ok")

    load_to_db(summaries)
    print(f"\nrun_summaries: {len(summaries)} rows → {DB_PATH}")
    print("Done.")


if __name__ == "__main__":
    main()
