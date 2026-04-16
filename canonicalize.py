#!/usr/bin/env python3
"""
canonicalize.py

Reads registry.json and produces two canonical views per run:
  - metrics_long.parquet : one row per (timestamp, cell) observation
  - events.parquet       : one row per discrete event (handover, RRC message)

Output: canonical/{run_id}/metrics_long.parquet (and events.parquet if applicable)

Usage:
    python3 canonicalize.py
"""

import json
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT  = Path(__file__).parent
DATA_ROOT     = PROJECT_ROOT
REGISTRY_PATH = PROJECT_ROOT / "registry" / "registry.json"
CANONICAL_DIR = PROJECT_ROOT / "canonical"

# ---------------------------------------------------------------------------
# Canonical schemas
# ---------------------------------------------------------------------------
METRICS_COLS = [
    "run_id", "timestamp", "latitude", "longitude",
    "pci", "cell_role", "network_tech", "band", "arfcn",
    "rsrp", "rsrq", "sinr",
]
EVENTS_COLS = [
    "run_id", "timestamp", "event_type", "description",
]

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

# LTE downlink band table: (band, F_low_DL_MHz, F_high_DL_MHz, N_offs_DL)
LTE_DL_BANDS = [
    (1, 2110, 2170, 0),
    (2, 1930, 1990, 600),
    (3, 1805, 1880, 1200),
    (4, 2110, 2155, 1950),
    (5, 869, 894, 2400),
    (6, 875, 885, 2650),
    (7, 2620, 2690, 2750),
    (8, 925, 960, 3450),
    (9, 1844.9, 1879.9, 3800),
    (10, 2110, 2170, 4150),
    (11, 1475.9, 1495.9, 4750),
    (12, 729, 746, 5010),
    (13, 746, 756, 5180),
    (14, 758, 768, 5280),
    (17, 734, 746, 5730),
    (18, 860, 875, 5850),
    (19, 875, 890, 6000),
    (20, 791, 821, 6150),
    (21, 1495.9, 1510.9, 6450),
    (22, 3510, 3590, 6600),
    (23, 2180, 2200, 7500),
    (24, 1525, 1559, 7700),
    (25, 1930, 1995, 8040),
    (26, 859, 894, 8690),
    (27, 852, 869, 9040),
    (28, 758, 803, 9210),
    (29, 717, 728, 9660),
    (30, 2350, 2360, 9770),
    (31, 462.5, 467.5, 9870),
    (32, 1452, 1496, 9920),
    (33, 1900, 1920, 36000),
    (34, 2010, 2025, 36200),
    (35, 1850, 1910, 36350),
    (36, 1930, 1990, 36950),
    (37, 1910, 1930, 37550),
    (38, 2570, 2620, 37750),
    (39, 1880, 1920, 38250),
    (40, 2300, 2400, 38650),
    (41, 2496, 2690, 39650),
    (42, 3400, 3600, 41590),
    (43, 3600, 3800, 43590),
    (44, 703, 803, 45590),
    (45, 1447, 1467, 46590),
    (46, 5150, 5925, 46790),
    (47, 5855, 5925, 54540),
    (48, 3550, 3700, 55240),
    (49, 3550, 3700, 56740),
    (50, 1432, 1517, 58240),
    (51, 1427, 1432, 59090),
    (52, 3300, 3400, 59140),
    (53, 2483.5, 2495, 60140),
    (65, 2110, 2200, 65536),
    (66, 2110, 2200, 66436),
    (67, 738, 758, 67336),
    (68, 753, 783, 67536),
    (69, 2570, 2620, 67836),
    (70, 1995, 2020, 68336),
    (71, 617, 652, 68586),
    (72, 461, 466, 68936),
    (73, 460, 470, 68986),
    (74, 1475, 1518, 69036),
    (75, 1432, 1517, 69466),
    (76, 1427, 1432, 70316),
    (85, 728, 746, 70366),
    (87, 420, 430, 70546),
    (88, 422, 432, 70646),
]

def dl_mhz_to_earfcn(freq_mhz, band=None):
    """
    Convert LTE downlink frequency (MHz) to EARFCN.

    If band is None → returns all valid (band, EARFCN) matches.
    If band is given → returns a single EARFCN.
    """
    matches = []

    for b, f_low, f_high, n_offs in LTE_DL_BANDS:
        if f_low <= freq_mhz <= f_high:
            earfcn = int(round(n_offs + (freq_mhz - f_low) / 0.1))
            matches.append((b, earfcn))

    if band is not None:
        for b, earfcn in matches:
            if b == band:
                return earfcn
        return None

    return matches

def col(df: pd.DataFrame, name: str) -> pd.Series:
    """Return df[name] if it exists, else a NaN Series with the same index."""
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def parse_ts(series: pd.Series, seed_date: str) -> pd.Series:
    """
    Parse a string Series to Timestamps.
    Prepends seed_date for time-only strings (HH:MM:SS...).
    Strips trailing timezone names (MDT, MST, etc.) that confuse pandas.
    """
    s = series.dropna().astype(str)
    s = s.str.replace(r"\s+(MDT|MST|UTC|GMT|PDT|PST|CDT|CST|EDT|EST)$", "", regex=True)
    if s.str.match(r"^\d{2}:\d{2}:\d{2}").any():
        s = seed_date + " " + s
    parsed = pd.to_datetime(s, errors="coerce")
    if hasattr(parsed.dt, "tz") and parsed.dt.tz is not None:
        parsed = parsed.dt.tz_localize(None)
    # Re-index to original series index (NaT for dropped NAs)
    return parsed.reindex(series.index)


def strip_tz(series: pd.Series) -> pd.Series:
    """Remove timezone info from a datetime Series."""
    if hasattr(series.dt, "tz") and series.dt.tz is not None:
        return series.dt.tz_localize(None)
    return series


def gps_merge(df: pd.DataFrame, df_gps: pd.DataFrame,
              lat_col: str, lon_col: str, ts_col: str) -> pd.DataFrame:
    """
    Merge GPS coordinates onto df by nearest timestamp (10s tolerance).
    df must already have a parsed 'timestamp' column.
    Returns df with '_lat' and '_lon' columns added.
    """
    gps = df_gps[[ts_col, lat_col, lon_col]].copy()
    gps = gps.rename(columns={ts_col: "_gts", lat_col: "_lat", lon_col: "_lon"})
    gps = gps.dropna(subset=["_gts", "_lat", "_lon"]).sort_values("_gts")

    df_sorted = df.sort_values("timestamp").copy()
    merged = pd.merge_asof(
        df_sorted, gps,
        left_on="timestamp", right_on="_gts",
        tolerance=pd.Timedelta("10s"),
        direction="nearest",
    ).drop(columns=["_gts"])
    return merged


NUMERIC_COLS = {"latitude", "longitude", "pci", "arfcn", "rsrp", "rsrq", "sinr"}


def enforce_schema(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """
    Add missing columns as NaN, coerce numeric columns to float
    (handles Nemo multi-value strings like '975, 2050' and blank spaces),
    normalize 'band' as string (can be int 48 or string 'n77'),
    and return only the canonical columns in order.
    """
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
        elif c in NUMERIC_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        elif c == "band":
            # Normalize as string; blank/whitespace-only → NaN
            df[c] = df[c].astype(str).str.strip().replace({"nan": pd.NA, "": pd.NA})
    return df[cols].copy()


# ---------------------------------------------------------------------------
# Nemo
# ---------------------------------------------------------------------------

def nemo_extract(series: pd.Series, col_name: str) -> pd.Series:
    """
    Nemo CSVs have two export formats:
      - Clean:  column value is just a float, e.g. -75.0
      - Packed: column value embeds the name, e.g. 'RSRP (LTE pcell):-75.0 RSRP (LTE detected):-80.1'

    This function handles both by trying direct numeric conversion first,
    then falling back to regex extraction using the column name as a key.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() > 0:
        return numeric

    # Packed format: escape special regex chars in col_name, then extract first value
    import re as _re
    match = _re.search(r"\((.*?)\)", col_name)
    # print(col_name)
    # print(match)
    if match:
        key = match.group(1)
        key = f"({key})"
        key = _re.escape(key)
    else:
        raise Exception("Column name not as expected!!")
    pattern = _re.compile(rf"{key}\s*:\s*([-\d.]+)")
    extracted = series.astype(str).str.extract(pattern, expand=False)
    # print(extracted.value_counts())
    return pd.to_numeric(extracted, errors="coerce")

def _nemo_load(run: dict) -> pd.DataFrame:
    meta = run["file_metadata"]["metrics"]
    df = pd.read_csv(DATA_ROOT / run["base_path"] / meta["filename"], low_memory=False)
    df["timestamp"] = parse_ts(df["Time"], run["date"])
    return df


def _nemo_attach_gps(df: pd.DataFrame, run: dict) -> pd.DataFrame:
    """Attach lat/lon from the GPS CSV file if present, else NaN columns."""
    gps_meta = run["file_metadata"].get("gps")
    if gps_meta:
        df_gps = pd.read_csv(DATA_ROOT / run["base_path"] / gps_meta["filename"], low_memory=False)
        df_gps["_gps_ts"] = parse_ts(df_gps["Time"], run["date"])
        df_gps = df_gps.dropna(subset=["_gps_ts", "Latitude", "Longitude"])
        df_gps = df_gps.sort_values("_gps_ts") 

        df = df.sort_values("timestamp")
        df = pd.merge_asof(
            df, df_gps[["_gps_ts", "Latitude", "Longitude"]],
            left_on="timestamp", right_on="_gps_ts",
            tolerance=pd.Timedelta("10s"), direction="nearest"
        ).drop(columns=["_gps_ts"])
    else:
        df["Latitude"] = np.nan
        df["Longitude"] = np.nan
    return df


def canonicalize_nemo_metrics(run: dict) -> pd.DataFrame:
    df = _nemo_load(run)
    df = _nemo_attach_gps(df, run)
    run_id = run["run_id"]
    rows = []

    cell_definitions = [
        # (rsrp_col, rsrq_col, sinr_col, pci_col, band_col, arfcn_col, role, tech)
        ("RSRP (LTE pcell)", "RSRQ (LTE pcell)", "SINR (LTE pcell)",
         "Physical cell identity (LTE pcell)", "Band (LTE pcell)", "Channel number (LTE pcell)",
         "serving", "LTE"),
        ("RSRP (LTE scell)", "RSRQ (LTE scell)", "SINR (LTE scell)",
         "Physical cell identity (LTE scell)", "Band (LTE scell)", "Channel number (LTE scell)",
         "secondary", "LTE"),
        ("RSRP (NR scell)", "RSRQ (NR scell)", "SINR (NR scell)",
         "Physical cell identity (NR scell)", "Band (NR scell)", None,
         "secondary", "NR"),
    ]

    for rsrp_c, rsrq_c, sinr_c, pci_c, band_c, arfcn_c, role, tech in cell_definitions:
        if rsrp_c not in df.columns:
            continue
        # nemo_extract handles both clean float columns and packed "Key:Value" strings
        rsrp_numeric = nemo_extract(df[rsrp_c], rsrp_c)
        mask = rsrp_numeric.notna()
        if not mask.any():
            continue
        s = df[mask]
        # handle bands by removing letters and only retaining the digits.
        band_series = col(s, band_c)
        if not band_series.empty:
            band_series = band_series.str.extract(r'band\s*(\d+)', expand=False)
            print(len(band_series))
            print(len(s['timestamp']))
        rows.append(pd.DataFrame({
            "run_id":       run_id,
            "timestamp":    s["timestamp"],
            "latitude":     s["Latitude"],
            "longitude":    s["Longitude"],
            "pci":          nemo_extract(col(s, pci_c), pci_c) if pci_c in df.columns else np.nan,
            "cell_role":    role,
            "network_tech": tech,
            "band":         band_series,
            "arfcn":        nemo_extract(col(s, arfcn_c), arfcn_c) if arfcn_c and arfcn_c in df.columns else np.nan,
            "rsrp":         rsrp_numeric[mask],
            "rsrq":         nemo_extract(col(s, rsrq_c), rsrq_c) if rsrq_c in df.columns else np.nan,
            "sinr":         nemo_extract(col(s, sinr_c), sinr_c) if sinr_c in df.columns else np.nan,
        }))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=METRICS_COLS)


def canonicalize_nemo_events(run: dict) -> Optional[pd.DataFrame]:
    """Parse Nemo RRC TXT: each message block has a Time line + message type name."""
    events_meta = run["file_metadata"].get("events")
    if not events_meta:
        return None

    filepath = DATA_ROOT / run["base_path"] / events_meta["filename"]
    content = filepath.read_text(errors="replace")

    # Pattern: "Time:\t18:06:44.190\n\nMessageTypeName\t..."
    block_re = re.compile(r"Time:\s+([\d:.]+)\s*\n+([A-Za-z][A-Za-z0-9_\-]+)", re.MULTILINE)
    records = [
        {"run_id": run["run_id"],
         "timestamp": run["date"] + " " + m.group(1),
         "event_type": "rrc_message",
         "description": m.group(2)}
        for m in block_re.finditer(content)
    ]
    if not records:
        return None

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# SigCap
# ---------------------------------------------------------------------------

def canonicalize_sigcap(run: dict) -> pd.DataFrame:
    meta = run["file_metadata"]["metrics"]
    df = pd.read_csv(DATA_ROOT / run["base_path"] / meta["filename"], low_memory=False)

    df["timestamp"] = strip_tz(pd.to_datetime(df["timestamp"], errors="coerce"))

    role_map = {"primary": "serving"}
    df["cell_role"] = df["primary/other*"].map(role_map).fillna("neighbor")

    tech_map = {"lte": "LTE", "nr": "NR", "nr-signalstrapi": "NR"}
    df["network_tech"] = df["lte/nr"].str.lower().map(tech_map).fillna(df["lte/nr"].str.upper())

    return pd.DataFrame({
        "run_id":       run["run_id"],
        "timestamp":    df["timestamp"],
        "latitude":     df["latitude"],
        "longitude":    df["longitude"],
        "pci":          df["pci"],
        "cell_role":    df["cell_role"],
        "network_tech": df["network_tech"],
        "band":         col(df, "band*"),
        "arfcn":        col(df, "lte-earfcn/nr-arfcn"),
        "rsrp":         df["rsrp"],
        "rsrq":         df["rsrq"],
        "sinr":         col(df, "lte-rssi/nr-sinr").where(df["lte/nr"].str.lower().str.startswith("nr")),
    })


def canonicalize_sigcap_events(run: dict) -> Optional[pd.DataFrame]:
    meta = run["file_metadata"]["metrics"]
    df = pd.read_csv(DATA_ROOT / run["base_path"] / meta["filename"], low_memory=False)

    df["timestamp"] = strip_tz(pd.to_datetime(df["timestamp"], errors="coerce"))

    role_map = {"primary": "serving"}
    df["cell_role"] = df["primary/other*"].map(role_map).fillna("neighbor")

    # Events here are handovers, so capture that as changing carrier/PCI due to A3/A2/cell reselection.
    # Only see the serving cell changes.
    primary_df = df[df["cell_role"] == "serving"]
    primary_df["pci_change"] = primary_df["pci"] != primary_df["pci"].shift()
    primary_df["freq_change"] = primary_df["freq*"] != primary_df["freq*"].shift()


    primary_df["handover_event"] = np.select(
        [
            (primary_df["pci_change"] & ~primary_df["freq_change"]),   # PCI changed only
            (~primary_df["pci_change"] & primary_df["freq_change"]),   # carrier changed only
            (primary_df["pci_change"] & primary_df["freq_change"])     # both changed
        ],
        [
            "intra_frequency_handover",
            "inter_frequency_handover",
            "inter_frequency_inter_cell_handover"
        ],
        default="none"
    )
    primary_df = primary_df.drop(labels=["pci_change", "freq_change"], axis=1)

    return pd.DataFrame({
        "run_id":      run["run_id"],
        "timestamp":   primary_df["timestamp"],
        "event_type":  "handover",
        "description": primary_df["handover_event"],
    })


# ---------------------------------------------------------------------------
# GNetTrack Pro
# ---------------------------------------------------------------------------

GNETTRACK_TS_FMT = "%Y.%m.%d_%H.%M.%S"

GNETTRACK_TECH_MAP = {
    "5g": "NR", "5g nsa": "NR", "4g": "LTE", "lte": "LTE",
    "3g": "3G", "2g": "2G",
}


def _read_gnettrack(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep="\t", low_memory=False)
    df["timestamp"] = pd.to_datetime(df["Timestamp"], format=GNETTRACK_TS_FMT, errors="coerce")
    return df


def canonicalize_gnettrack_metrics(run: dict) -> pd.DataFrame:
    frames = []
    for role, meta in run["file_metadata"].items():
        if not role.startswith("metrics"):
            continue
        df = _read_gnettrack(DATA_ROOT / run["base_path"] / meta["filename"])
        tech = col(df, "NetworkTech").str.lower().map(GNETTRACK_TECH_MAP)
        # handle bands by removing prefix "L" from LTE bands
        band_series = col(df, "BAND")
        if not band_series.empty:
            band_series = band_series.str.replace("L", "")
        frames.append(pd.DataFrame({
            "run_id":       run["run_id"],
            "timestamp":    df["timestamp"],
            "latitude":     col(df, "Latitude"),
            "longitude":    col(df, "Longitude"),
            "pci":          np.nan,          # GNetTrack doesn't report PCI for serving cell
            "cell_role":    "serving",
            "network_tech": tech,
            "band":         col(df, "BAND"),
            "arfcn":        col(df, "ARFCN"),
            "rsrp":         col(df, "Level"),
            "rsrq":         col(df, "Qual"),
            "sinr":         col(df, "SNR"),
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=METRICS_COLS)


def canonicalize_gnettrack_events(run: dict) -> Optional[pd.DataFrame]:
    frames = []
    for role, meta in run["file_metadata"].items():
        if not role.startswith("metrics"):
            continue
        df = _read_gnettrack(DATA_ROOT / run["base_path"] / meta["filename"])
        if "EVENT" not in df.columns:
            continue
        events = df[df["EVENT"].notna() & (df["EVENT"].astype(str).str.strip() != "") & (df["EVENT"].astype(str).str.strip() != "LOG START")]
        if events.empty:
            continue
        detail = col(events, "EVENTDETAILS").astype(str).replace("nan", "")
        frames.append(pd.DataFrame({
            "run_id":      run["run_id"],
            "timestamp":   events["timestamp"],
            "event_type":  "handover",
            "description": events["EVENT"].astype(str) + " | " + detail,
        }))
    return pd.concat(frames, ignore_index=True) if frames else None


# ---------------------------------------------------------------------------
# Quectel
# ---------------------------------------------------------------------------

def canonicalize_quectel(run: dict) -> pd.DataFrame:
    frames = []
    for role, meta in run["file_metadata"].items():
        df = pd.read_csv(DATA_ROOT / run["base_path"] / meta["filename"], low_memory=False)
        df["timestamp"] = pd.to_datetime(col(df, "Time"), errors="coerce")
        tech_map = {"LTE": "LTE", "NR": "NR", "NR5G": "NR", "5G": "NR", "WCDMA": "3G", "GSM": "2G"}
        network_tech = col(df, "Type").str.upper().map(tech_map).fillna(col(df, "Type").str.upper())

        rsrp = pd.to_numeric(col(df, "RSRP"), errors="coerce")
        rsrp = rsrp.where(rsrp.between(-160, -20))  # filter physically impossible values

        frames.append(pd.DataFrame({
            "run_id":       run["run_id"],
            "timestamp":    df["timestamp"],
            "latitude":     np.nan,
            "longitude":    np.nan,
            "pci":          col(df, "PCI"),
            "cell_role":    "neighbor",   # passive static scanner
            "network_tech": network_tech,
            "band":         col(df, "Band"),
            "arfcn":        col(df, "Freq"),
            "rsrp":         rsrp,
            "rsrq":         col(df, "RSRQ"),
            "sinr":         np.nan,
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=METRICS_COLS)


# ---------------------------------------------------------------------------
# Viavi
# ---------------------------------------------------------------------------

def _viavi_ts(df: pd.DataFrame) -> pd.Series:
    """Combine Viavi's quoted Date column + Time column into a Timestamp Series."""
    combined = (
        df["Date"].astype(str).str.strip('"').str.strip()
        + " "
        + df["Time"].astype(str).str.replace(
            r"\s+(MDT|MST|UTC|GMT|PDT|PST|CDT|CST|EDT|EST)$", "", regex=True
        )
    )
    return pd.to_datetime(combined, errors="coerce")


def canonicalize_viavi_cbrs(run: dict) -> pd.DataFrame:
    meta = run["file_metadata"]["metrics"]
    df = pd.read_csv(DATA_ROOT / run["base_path"] / meta["filename"], low_memory=False)
    df["timestamp"] = _viavi_ts(df)

    # Attach GPS from the companion GPS CSV (scanner has no GPS lock)
    gps_meta = run["file_metadata"].get("gps")
    if gps_meta:
        df_gps = pd.read_csv(DATA_ROOT / run["base_path"] / gps_meta["filename"], low_memory=False)
        df_gps["_gts"] = strip_tz(pd.to_datetime(df_gps["Time"], errors="coerce"))
        df_gps = df_gps.dropna(subset=["_gts", "latitude", "longitude"]).sort_values("_gts")
        df = df.sort_values("timestamp")
        df = pd.merge_asof(
            df, df_gps[["_gts", "latitude", "longitude"]],
            left_on="timestamp", right_on="_gts",
            tolerance=pd.Timedelta("10s"), direction="nearest"
        ).drop(columns=["_gts"])
        lat_col, lon_col = "latitude", "longitude"
    else:
        lat_col, lon_col = None, None

    df['Frequency'] = df['Frequency'].apply(lambda x: x/1e6) # MHz
    df['Frequency'] = df['Frequency'].apply(dl_mhz_to_earfcn, band=48)

    return pd.DataFrame({
        "run_id":       run["run_id"],
        "timestamp":    df["timestamp"],
        "latitude":     df[lat_col] if lat_col else np.nan,
        "longitude":    df[lon_col] if lon_col else np.nan,
        "pci":          col(df, "PCI"),
        "cell_role":    "neighbor",
        "network_tech": "LTE",
        "band":         48,               # CBRS = Band 48
        "arfcn":        col(df, "Frequency"),
        "rsrp":         col(df, "RSRP"),
        "rsrq":         col(df, "RSRQ"),
        "sinr":         col(df, "RS SINR"),
    })


def canonicalize_viavi_5gnr(run: dict) -> pd.DataFrame:
    frames = []
    for role, meta in run["file_metadata"].items():
        if not role.startswith("metrics"):
            continue
        df = pd.read_csv(DATA_ROOT / run["base_path"] / meta["filename"], low_memory=False)
        df["timestamp"] = _viavi_ts(df)
        # Scanner Latitude/Longitude are "---" (no GPS lock) — leave as NaN
        df["Center Frequency (MHz)"] = 624384 # convert to NR ARFCN
        frames.append(pd.DataFrame({
            "run_id":       run["run_id"],
            "timestamp":    df["timestamp"],
            "latitude":     np.nan,
            "longitude":    np.nan,
            "pci":          col(df, "PCI"),
            "cell_role":    "neighbor",
            "network_tech": "NR" if "NR" in run['network_tech'] else "LTE", # keep it simple
            "band":         "n77",
            "arfcn":        col(df, "Center Frequency (MHz)"),
            "rsrp":         col(df, "S-SS RSRP (dBm)"),
            "rsrq":         np.nan,
            "sinr":         np.nan,
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=METRICS_COLS)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def canonicalize_run(run: dict):
    run_id = run["run_id"]
    tool   = run["source_tool"]
    out_dir = CANONICAL_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_df: Optional[pd.DataFrame] = None
    events_df:  Optional[pd.DataFrame] = None

    if tool == "nemo":
        metrics_df = canonicalize_nemo_metrics(run)
        events_df  = canonicalize_nemo_events(run)
    elif tool == "sigcap":
        metrics_df = canonicalize_sigcap(run)
        events_df = canonicalize_sigcap_events(run)
    elif tool == "gnettrack_pro":
        metrics_df = canonicalize_gnettrack_metrics(run)
        events_df  = canonicalize_gnettrack_events(run)
    elif tool == "quectel":
        metrics_df = canonicalize_quectel(run)
    elif "viavi" in tool:
        if run["run_id"] == "viavi_october":
            metrics_df = canonicalize_viavi_cbrs(run)
        else:
            metrics_df = canonicalize_viavi_5gnr(run)
    else:
        print(f"  [skip] unknown tool: {tool}")
        return

    if metrics_df is not None and not metrics_df.empty:
        metrics_df = enforce_schema(metrics_df, METRICS_COLS)
        path = out_dir / "metrics_long.parquet"
        metrics_df.to_parquet(path, index=False)
        print(f"  metrics_long : {len(metrics_df):>9,} rows  →  {path.relative_to(PROJECT_ROOT)}")
    else:
        print(f"  metrics_long : (empty)")

    if events_df is not None and not events_df.empty:
        events_df = enforce_schema(events_df, EVENTS_COLS)
        path = out_dir / "events.parquet"
        events_df.to_parquet(path, index=False)
        print(f"  events       : {len(events_df):>9,} rows  →  {path.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open(REGISTRY_PATH) as f:
        registry = json.load(f)

    CANONICAL_DIR.mkdir(exist_ok=True)

    for run in registry["runs"]:
        print(f"\n[{run['run_id']}]")
        try:
            canonicalize_run(run)
        except Exception as e:
            import traceback
            print(f"  ERROR: {e}")
            traceback.print_exc()

    print("\nDone.")


if __name__ == "__main__":
    main()
