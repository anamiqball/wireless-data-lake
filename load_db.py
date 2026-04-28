#!/usr/bin/env python3

import json
from pathlib import Path

import duckdb
import pandas as pd

PROJECT_ROOT   = Path(__file__).parent
CANONICAL_DIR  = PROJECT_ROOT / "canonical"
REGISTRY_PATH  = PROJECT_ROOT / "registry" / "registry.json"
DB_PATH        = PROJECT_ROOT / "lake.db"


def load_parquets(table_name: str, con: duckdb.DuckDBPyConnection):
    frames = []
    for run_dir in sorted(CANONICAL_DIR.iterdir()):
        f = run_dir / f"{table_name}.parquet"
        if f.exists():
            frames.append(pd.read_parquet(f))

    if not frames:
        print(f"  {table_name}: no files found, skipping")
        return

    df = pd.concat(frames, ignore_index=True)
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM df")
    print(f"  {table_name}: {len(df):>12,} rows across {len(frames)} runs")


def load_summaries(con: duckdb.DuckDBPyConnection):
    rows = []
    for run_dir in sorted(CANONICAL_DIR.iterdir()):
        f = run_dir / "summary.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    if not rows:
        print("  run_summaries: no summary.json files found, skipping")
        return
    df = pd.DataFrame(rows)
    con.execute("DROP TABLE IF EXISTS run_summaries")
    con.execute("CREATE TABLE run_summaries AS SELECT * FROM df")
    print(f"  run_summaries: {len(df):>12,} rows across {len(rows)} runs")


def load_runs(con: duckdb.DuckDBPyConnection):
    with open(REGISTRY_PATH) as f:
        registry = json.load(f)

    rows = []
    for run in registry["runs"]:
        rows.append({
            "run_id":       run["run_id"],
            "source_tool":  run["source_tool"],
            "operator":     run["operator"],
            "platform":     run["platform"],
            "mobility":     run["mobility"],
            "scenario":     run["scenario"],
            "date":         run["date"],
            "network_tech": ", ".join(run["network_tech"]),
            "has_gps":      run["has_gps"],
            "has_events":   run["has_events"],
            "description":  run["description"],
        })

    df = pd.DataFrame(rows)
    con.execute("DROP TABLE IF EXISTS runs")
    con.execute("CREATE TABLE runs AS SELECT * FROM df")
    print(f"  runs:         {len(df):>12,} rows")


def main():
    print(f"Writing to {DB_PATH}\n")
    con = duckdb.connect(str(DB_PATH))

    load_runs(con)
    load_parquets("metrics_long", con)
    load_parquets("events", con)
    load_summaries(con)

    print("\nTable sizes in DB:")
    for table in ["runs", "metrics_long", "events", "run_summaries"]:
        try:
            n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table:15s} {n:>12,} rows")
        except Exception:
            pass

    con.close()
    print(f"\nDone → {DB_PATH}")


if __name__ == "__main__":
    main()
