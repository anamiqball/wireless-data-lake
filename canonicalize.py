#!/usr/bin/env python3

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT  = Path(__file__).parent
DATA_ROOT     = PROJECT_ROOT
REGISTRY_PATH = PROJECT_ROOT / "registry" / "registry.json"
CANONICAL_DIR = PROJECT_ROOT / "canonical"

METRICS_COLS = [
    "run_id", "timestamp", "latitude", "longitude",
    "pci", "cell_role", "network_tech", "band", "arfcn",
    "rsrp", "rsrq", "sinr",
]
EVENTS_COLS = [
    "run_id", "timestamp", "event_type", "description",
]

NUMERIC_COLS = {"latitude", "longitude", "pci", "arfcn", "rsrp", "rsrq", "sinr"}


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
    return df[name] if name in df.columns else pd.Series(np.nan, index=df.index)


def parse_ts(series: pd.Series, seed_date: str) -> pd.Series:
    s = series.dropna().astype(str)
    s = s.str.replace(r"\s+(MDT|MST|UTC|GMT|PDT|PST|CDT|CST|EDT|EST)$", "", regex=True)
    if s.str.match(r"^\d{2}:\d{2}:\d{2}").any():
        s = seed_date + " " + s
    parsed = pd.to_datetime(s, errors="coerce")
    if hasattr(parsed.dt, "tz") and parsed.dt.tz is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed.reindex(series.index)


def strip_tz(series: pd.Series) -> pd.Series:
    if hasattr(series.dt, "tz") and series.dt.tz is not None:
        return series.dt.tz_localize(None)
    return series


def enforce_schema(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
        elif c in NUMERIC_COLS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        elif c == "band":
            df[c] = df[c].astype(str).str.strip().replace({"nan": pd.NA, "": pd.NA})
    return df[cols].copy()


def nemo_extract(series: pd.Series, col_name: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() > 0:
        return numeric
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


def _parse_gpx(filepath: Path, seed_date: str) -> pd.DataFrame:
    tree = ET.parse(filepath)
    root = tree.getroot()
    ns = "http://www.topografix.com/GPX/1/1"
    trkpts = root.findall(f".//{{{ns}}}trkpt") or root.findall(".//trkpt")
    rows = []
    for pt in trkpts:
        lat = pt.get("lat")
        lon = pt.get("lon")
        time_el = pt.find(f"{{{ns}}}time")
        if time_el is None:
            time_el = pt.find("time")
        t = time_el.text if time_el is not None else None
        if lat and lon and t:
            rows.append({"_gps_ts": t, "Latitude": float(lat), "Longitude": float(lon)})
    gps = pd.DataFrame(rows)
    if gps.empty:
        return gps
    gps["_gps_ts"] = (
        pd.to_datetime(gps["_gps_ts"], errors="coerce", utc=True)
        .dt.tz_convert("US/Mountain")
        .dt.tz_localize(None)
    )
    return gps.dropna(subset=["_gps_ts"]).sort_values("_gps_ts")


def _nemo_attach_gps(df: pd.DataFrame, run: dict) -> pd.DataFrame:
    gps_meta = run["file_metadata"].get("gps")
    gpx_meta = run["file_metadata"].get("gps_gpx")

    if gps_meta:
        df_gps = pd.read_csv(DATA_ROOT / run["base_path"] / gps_meta["filename"], low_memory=False)
        df_gps["_gps_ts"] = parse_ts(df_gps["Time"], run["date"])
        df_gps = df_gps.dropna(subset=["_gps_ts", "Latitude", "Longitude"]).sort_values("_gps_ts")
    elif gpx_meta:
        df_gps = _parse_gpx(DATA_ROOT / run["base_path"] / gpx_meta["filename"], run["date"])
    else:
        df["Latitude"] = np.nan
        df["Longitude"] = np.nan
        return df

    if df_gps.empty:
        df["Latitude"] = np.nan
        df["Longitude"] = np.nan
        return df

    df = df.sort_values("timestamp")
    df = pd.merge_asof(
        df, df_gps[["_gps_ts", "Latitude", "Longitude"]],
        left_on="timestamp", right_on="_gps_ts",
        tolerance=pd.Timedelta("10s"), direction="nearest"
    ).drop(columns=["_gps_ts"])
    return df


def canonicalize_nemo_metrics(run: dict) -> pd.DataFrame:
    df = _nemo_load(run)
    df = _nemo_attach_gps(df, run)
    run_id = run["run_id"]
    rows = []

    cell_definitions = [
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
    events_meta = run["file_metadata"].get("events")
    if not events_meta:
        return None

    filepath = DATA_ROOT / run["base_path"] / events_meta["filename"]
    content = filepath.read_text(errors="replace")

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

    primary_df = df[df["cell_role"] == "serving"].copy()
    primary_df["pci_change"] = primary_df["pci"] != primary_df["pci"].shift()
    primary_df["freq_change"] = primary_df["freq*"] != primary_df["freq*"].shift()

    primary_df["handover_event"] = np.select(
        [
            (primary_df["pci_change"] & ~primary_df["freq_change"]),
            (~primary_df["pci_change"] & primary_df["freq_change"]),
            (primary_df["pci_change"] & primary_df["freq_change"])
        ],
        [
            "intra_frequency_handover",
            "inter_frequency_handover",
            "inter_frequency_inter_cell_handover"
        ],
        default="none"
    )

    events = primary_df[primary_df["handover_event"] != "none"]
    if events.empty:
        return None

    return pd.DataFrame({
        "run_id":      run["run_id"],
        "timestamp":   events["timestamp"],
        "event_type":  "handover",
        "description": events["handover_event"],
    })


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
            "pci":          np.nan,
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
        events = df[
            df["EVENT"].notna()
            & (df["EVENT"].astype(str).str.strip() != "")
            & (df["EVENT"].astype(str).str.strip() != "LOG START")
        ]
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


def canonicalize_quectel(run: dict) -> pd.DataFrame:
    frames = []
    for role, meta in run["file_metadata"].items():
        df = pd.read_csv(DATA_ROOT / run["base_path"] / meta["filename"], low_memory=False)
        df["timestamp"] = pd.to_datetime(col(df, "Time"), errors="coerce")
        tech_map = {"LTE": "LTE", "NR": "NR", "NR5G": "NR", "5G": "NR", "WCDMA": "3G", "GSM": "2G"}
        network_tech = col(df, "Type").str.upper().map(tech_map).fillna(col(df, "Type").str.upper())

        rsrp = pd.to_numeric(col(df, "RSRP"), errors="coerce")
        rsrp = rsrp.where(rsrp.between(-160, -20))

        frames.append(pd.DataFrame({
            "run_id":       run["run_id"],
            "timestamp":    df["timestamp"],
            "latitude":     np.nan,
            "longitude":    np.nan,
            "pci":          col(df, "PCI"),
            "cell_role":    "neighbor",
            "network_tech": network_tech,
            "band":         col(df, "Band"),
            "arfcn":        col(df, "Freq"),
            "rsrp":         rsrp,
            "rsrq":         col(df, "RSRQ"),
            "sinr":         np.nan,
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=METRICS_COLS)


def _viavi_ts(df: pd.DataFrame) -> pd.Series:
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
        "band":         48,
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


def _validate(run: dict, metrics_df: Optional[pd.DataFrame], events_df: Optional[pd.DataFrame]):
    run_id = run["run_id"]

    if metrics_df is not None and not metrics_df.empty:
        ts_null_pct = metrics_df["timestamp"].isna().mean()
        if ts_null_pct > 0.5:
            print(f"  WARN [{run_id}] {ts_null_pct:.0%} of timestamps are null")

        if run.get("has_gps"):
            gps_coverage = metrics_df[["latitude", "longitude"]].dropna().shape[0] / len(metrics_df)
            if gps_coverage < 0.1:
                print(f"  WARN [{run_id}] has_gps=true but GPS coverage is only {gps_coverage:.0%}")

    if run.get("has_events") and (events_df is None or events_df.empty):
        print(f"  WARN [{run_id}] has_events=true but no events were produced")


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
        events_df  = canonicalize_sigcap_events(run)
    elif tool == "gnettrack_pro":
        metrics_df = canonicalize_gnettrack_metrics(run)
        events_df  = canonicalize_gnettrack_events(run)
    elif tool == "quectel":
        metrics_df = canonicalize_quectel(run)
    elif "viavi" in tool:
        if run["run_id"] == "viavi_october":
    elif "viavi" in tool:
        if run == "viavi_october":
            metrics_df = canonicalize_viavi_cbrs(run)
        else:
            metrics_df = canonicalize_viavi_5gnr(run)
    else:
        print(f"  [skip] unknown tool: {tool}")
        return

    _validate(run, metrics_df, events_df)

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
