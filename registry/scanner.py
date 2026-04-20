#!/usr/bin/env python3

import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
DATA_ROOT     = PROJECT_ROOT / "CS 6964 data dump"
SEED_PATH    = Path(__file__).parent / "seed.json"
REGISTRY_PATH = Path(__file__).parent / "registry.json"

TIMESTAMP_COLS = ["timestamp", "Timestamp", "TimeStamp", "Time", "time"]

GNETTRACK_FMT = "%Y.%m.%d_%H.%M.%S"

_TIME_ONLY_RE = re.compile(r"^\d{2}:\d{2}:\d{2}")


def _parse_series(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, format=GNETTRACK_FMT, errors="coerce")
    if parsed.notna().sum() > len(series) * 0.5:
        return parsed

    cleaned = series.str.replace(r"\s+(MDT|MST|UTC|GMT|PDT|PST|CDT|CST|EDT|EST)$", "", regex=True)
    parsed = pd.to_datetime(cleaned, errors="coerce", utc=False)
    return parsed


def _try_parse_times(series: pd.Series, seed_date: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    series = series.dropna().astype(str)
    if series.empty:
        return None, None

    if _TIME_ONLY_RE.match(series.iloc[0]) and seed_date:
        series = seed_date + " " + series

    parsed = _parse_series(series).dropna()
    if parsed.empty:
        return None, None

    if hasattr(parsed.dt, "tz") and parsed.dt.tz is not None:
        parsed = parsed.dt.tz_localize(None)

    return parsed.min().isoformat(), parsed.max().isoformat()


def get_time_range(df: pd.DataFrame, seed_date: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if "Date" in df.columns and "Time" in df.columns:
        combined = (
            df["Date"].astype(str).str.strip('"').str.strip()
            + " "
            + df["Time"].astype(str)
        )
        t_start, t_end = _try_parse_times(combined, seed_date=None)
        if t_start:
            return t_start, t_end

    for col in TIMESTAMP_COLS:
        if col not in df.columns:
            continue
        t_start, t_end = _try_parse_times(df[col], seed_date)
        if t_start:
            return t_start, t_end

    return None, None


def scan_csv(filepath: Path, seed_date: Optional[str] = None, sep: str = ",") -> dict:
    try:
        df = pd.read_csv(filepath, sep=sep, low_memory=False)
        t_start, t_end = get_time_range(df, seed_date)
        return {
            "columns":       list(df.columns),
            "row_count":     len(df),
            "time_start":    t_start,
            "time_end":      t_end,
            "file_size_kb":  round(os.path.getsize(filepath) / 1024, 1),
        }
    except Exception as e:
        return {"error": str(e)}


def scan_rrc_txt(filepath: Path) -> dict:
    try:
        content = filepath.read_text(errors="replace")
        matches = re.findall(r"^Time:\s+([\d:.]+)", content, re.MULTILINE)
        return {
            "row_count":    len(matches),
            "time_start":   matches[0]  if matches else None,
            "time_end":     matches[-1] if matches else None,
            "file_size_kb": round(os.path.getsize(filepath) / 1024, 1),
        }
    except Exception as e:
        return {"error": str(e)}


def scan_gpx(filepath: Path) -> dict:
    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
        ns = "http://www.topografix.com/GPX/1/1"
        trkpts = root.findall(f".//{{{ns}}}trkpt") or root.findall(".//trkpt")
        times  = [el.text for el in root.iter(f"{{{ns}}}time")] or \
                 [el.text for el in root.iter("time")]
        times  = [t for t in times if t]
        return {
            "row_count":    len(trkpts),
            "time_start":   times[0]  if times else None,
            "time_end":     times[-1] if times else None,
            "file_size_kb": round(os.path.getsize(filepath) / 1024, 1),
        }
    except Exception as e:
        return {"error": str(e)}


def scan_iperf_log(filepath: Path) -> dict:
    return {"file_size_kb": round(os.path.getsize(filepath) / 1024, 1)}


def scan_file(role: str, filename: str, base_path: str, seed_date: str) -> dict:
    filepath = DATA_ROOT / base_path / filename

    if not filepath.exists():
        return {"error": f"file not found: {filepath}"}

    ext = filepath.suffix.lower()

    if ext == ".gpx":
        return scan_gpx(filepath)

    if ext == ".log":
        return scan_iperf_log(filepath)

    if ext == ".txt":
        if role == "events":
            return scan_rrc_txt(filepath)
        else:
            return scan_csv(filepath, seed_date=seed_date, sep="\t")

    if ext == ".csv":
        return scan_csv(filepath, seed_date=seed_date)

    return {"file_size_kb": round(os.path.getsize(filepath) / 1024, 1)}


def main():
    with open(SEED_PATH) as f:
        seed = json.load(f)

    registry = {"runs": []}

    for run in seed["runs"]:
        print(f"\n[{run['run_id']}]")
        entry = dict(run)
        entry["file_metadata"] = {}

        for role, filename in run["files"].items():
            meta = scan_file(role, filename, run["base_path"], run["date"])
            entry["file_metadata"][role] = {"filename": filename, **meta}

            status = "error: " + meta["error"] if "error" in meta else \
                     f"{meta.get('row_count', '?')} rows | {meta.get('time_start','?')} → {meta.get('time_end','?')}"
            print(f"  {role:20s} {status}")

        registry["runs"].append(entry)

    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=2, default=str)

    print(f"\nRegistry written → {REGISTRY_PATH}")
    print(f"Total runs: {len(registry['runs'])}")


if __name__ == "__main__":
    main()
