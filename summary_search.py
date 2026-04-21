"""
Summary based dataset search, based on using MPNet embedding similarity.
Generated dataset summaries are represented in text, and MPNet is used to generate a vector embedding per summary text.
"""
from canonicalize import *
from registry.create_seed import tool_schemas, networktech_synonyms
from registry.scanner import scan_file
from summarize import _jlist, _cov

import argparse
import json
import math
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.util import cos_sim
from torch.utils.data import DataLoader
import torch
import duckdb
import pandas as pd

def create_new_seed_and_register(dataset_path: str):

    # FIRST: seed gen
    source_tool = ""
    found = []
    has_gps = False
    has_events = False
    operator = ""
    network_tech = []
    date = "2025-11-04" # this does not matter for accuracy, merely for GPS-metrics sync.
    gps_file = None
    metrics_file = None
    run_seed = {} # this is the final result to return.

    file_directory = str(dataset_path).split("/")[-1]
    base_path = dataset_path
    # print(f"base path is {base_path}")
    for file in Path(dataset_path).glob("*"):
        file_name = str(file)
        print(file_name)
        if ".gpx" in file_name:
            has_gps = True
            gps_file = file_name.split("/")[-1]
            found.append('gps')
            continue

        if "gnet" in file_name:
            # needs a special delimiter.
            file_df = pd.read_csv(str(file), sep="\t", low_memory=False)
            print(file_df.columns)
        elif ".csv" in file_name:
            file_df = pd.read_csv(str(file))
        else:
            continue

        if "gps" not in found:
            if "latitude" in [c.lower() for c in list(file_df.columns)]:
                has_gps = True
                gps_file = file_name.split("/")[-1]
                found.append('gps')

        # detect source tool
        if "tool" not in found:
            for tool in tool_schemas:
                present_columns = [
                    tool_column for tool_column in tool_schemas[tool] 
                    if tool_column in list(file_df.columns)
                ]

                if present_columns == tool_schemas[tool]:
                    source_tool = tool
                    found.append('tool')
                    metrics_file = file_name.split("/")[-1]
                    break

        if "event" not in found:
            if source_tool in ['sigcap', 'nemo', "gnettrack_pro"]:
                # these tools have events.
                has_events = True
                found.append('event')
        
        # detect operator
        match source_tool:
            case "nemo":
                # look in first entry of Summary
                first_summary_entry = file_df['Summary'].iloc[0]
                if 'Verizon' in first_summary_entry:
                    operator = 'Verizon'
                else:
                    operator = 'Unknown'
            case "quectel":
                mccs = list(file_df['MCC'].value_counts().index)
                if len(mccs) > 1:
                    operator = 'multi'
                else:
                    operator = list(file_df['Operatorname'].value_counts().index)[0]
            case "sigcap":
                operator = file_df['operator'].iloc[0]
            case "gnettrack_pro":
                operator = list(file_df['Operatorname'].value_counts().index)[0]
            case "viavi":
                operator = "unknown"
            case _: pass

        # detect network_tech
        tech = []
        match source_tool:
            case "nemo":
                # look in first entry of Summary
                measured_system_entries = list(file_df['Measured System'].value_counts().index)
                tech = measured_system_entries
            case "quectel":
                types = list(file_df['Type'].value_counts().index)
                tech = types
            case "sigcap":
                # lte/nr
                types = list(file_df['lte/nr'].value_counts().index)
                tech = types
            case "gnettrack_pro":
                # NetworkTech
                types = list(file_df['NetworkTech'].value_counts().index)
                tech = types
            case "viavi":
                # look at schema
                for column in list(file_df.columns):
                    if "LTE" in column:
                        tech = ['LTE']
                    elif 'NR' in column:
                        tech = ['NR']
            case _: pass
        
        for t in tech:
            if t.upper() in networktech_synonyms:
                network_tech.append(networktech_synonyms[t.upper()])
            else:
                network_tech.append(t.split(" ")[0])

        # remove duplicates
        network_tech = list(set(network_tech))
        # detect date

    if not metrics_file:
        raise Exception(f"Could not get a metrics file from dataset path {dataset_path}")
    if not gps_file:
        run_seed = {
            "run_id": file_directory,
            "source_tool": source_tool,
            "base_path": base_path,
            "has_gps": has_gps,
            "has_events": has_events,
            "operator": operator,
            "platform": "field", # all field measurements for now.
            "mobility": "field", # keep this for now.
            "network_tech": network_tech,
            "description": None,
            "scenario": None,
            "date": date,
            "files": {
                "metrics": metrics_file
            }
        }
    elif "gpx" in gps_file:
        run_seed = {
            "run_id": file_directory,
            "source_tool": source_tool,
            "base_path": base_path,
            "has_gps": has_gps,
            "has_events": has_events,
            "operator": operator,
            "platform": "field", # all field measurements for now.
            "mobility": "field", # keep this for now.
            "network_tech": network_tech,
            "description": None,
            "scenario": None,
            "date": date,
            "files": {
                "metrics": metrics_file,
                "gps_gpx": gps_file
            }
        }
    else:
        run_seed = {
            "run_id": file_directory,
            "source_tool": source_tool,
            "base_path": base_path,
            "has_gps": has_gps,
            "has_events": has_events,
            "operator": operator,
            "platform": "field", # all field measurements for now.
            "mobility": "field", # keep this for now.
            "network_tech": network_tech,
            "description": None,
            "scenario": None,
            "date": date,
            "files": {
                "metrics": metrics_file,
                "gps": gps_file
            }
        }
    
    # SECOND: Register

    entry = dict(run_seed)
    entry["file_metadata"] = {}
    for role, filename in run_seed["files"].items():
        base_path_for_scanner = run_seed['base_path'].split("/")[-1]
        meta = scan_file(role, filename, base_path_for_scanner, run_seed["date"])
        entry["file_metadata"][role] = {"filename": filename, **meta}

        status = "error: " + meta["error"] if "error" in meta else \
                    f"{meta.get('row_count', '?')} rows | {meta.get('time_start','?')} → {meta.get('time_end','?')}"
        print(f"  {role:20s} {status}")

    return entry

def canonicalize_new_dataset(run: dict):
    run_id = run["run_id"]
    tool   = run["source_tool"]
    out_dir = CANONICAL_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = None
    events_df = None

    # # edit run base path to ensure compliance with canonicalization file path format
    # DATA_DUMP_ROOT = str(Path(__file__) / "CS 6964 data dump-selected")
    # run['base_path'] = DATA_DUMP_ROOT + run[]

    print(f'run base path: {run["base_path"]}')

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
        if "LTE" in run["network_tech"]:
            metrics_df = canonicalize_viavi_cbrs(run)
        else:
            metrics_df = canonicalize_viavi_5gnr(run)
    else:
        print(f"  [skip] unknown tool: {tool}")
        return (None,None) # keep signature

    if metrics_df is not None and not metrics_df.empty:
        metrics_df = enforce_schema(metrics_df, METRICS_COLS)
        # path = out_dir / "metrics_long.parquet"
        # metrics_df.to_parquet(path, index=False)

        # print(f"  metrics_long : {len(metrics_df):>9,} rows  →  {path.relative_to(PROJECT_ROOT)}")
    # else:
    #     print(f"  metrics_long : (empty)")

    if events_df is not None and not events_df.empty:
        events_df = enforce_schema(events_df, EVENTS_COLS)
        # print(f"  events       : {len(events_df):>9,} rows  →  {path.relative_to(PROJECT_ROOT)}")

    return (metrics_df, events_df)

def summarize_new_dataset(run: dict, m: pd.DataFrame, e: pd.DataFrame) -> dict:
    run_id       = run["run_id"]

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


def fine_tune(df: pd.DataFrame):

    train_examples = []

    # cell_roles, arfcns, bands are stored as JSON strings in the DB — parse them to lists
    df = df.copy()
    for col in ['cell_roles', 'arfcns', 'bands']:
        df[col] = df[col].apply(lambda x: json.loads(x) if isinstance(x, str) else (x or []))

    sentences = df.apply(analyze_summary_values_ft, axis=1).to_list()

    # Teaching RSRP similarity
    for j in range(len(df)):
        for i,row in df.iterrows():
            if i == j: continue
            rsrp_m, rsrp10, rsrp90 = df.iloc[j][['rsrp_mean', 'rsrp_p10', 'rsrp_p90',]]
            rsrp_m_2, rsrp10_2, rsrp90_2 = row[['rsrp_mean', 'rsrp_p10', 'rsrp_p90',]]
    
            if abs(rsrp_m-rsrp_m_2) <= 5 and abs(rsrp10-rsrp10_2) <= 5 and abs(rsrp90-rsrp90_2) <= 5:
                train_examples.append(
                    InputExample(
                        texts=[sentences[j], sentences[i]], 
                        label=1.0
                    ),
                )
    
                train_examples.append(
                    InputExample(
                        texts=[sentences[i], sentences[j]], 
                        label=1.0
                    ),
                )
    
    # Teaching geographical similarity
    for j in range(len(df)):
        for i,row in df.iterrows():
            if i == j: continue
            geo_center_lat, geo_center_lon, geo_min_lat, geo_max_lat, geo_min_lon, geo_max_lon = df.iloc[j][
                ['geo_centroid_lat', 'geo_centroid_lon', 'geo_lat_min', 'geo_lat_max', 'geo_lon_min', 'geo_lon_max',]
            ]
            geo_center_lat_2, geo_center_lon_2, geo_min_lat_2, geo_max_lat_2, geo_min_lon_2, geo_max_lon_2 = row[
                ['geo_centroid_lat', 'geo_centroid_lon', 'geo_lat_min', 'geo_lat_max', 'geo_lon_min', 'geo_lon_max',]
            ]
    
            if None not in (geo_center_lat, geo_center_lon, geo_center_lat_2, geo_center_lon_2) and \
                abs(geo_center_lat-geo_center_lat_2) <= 0.01 and \
                abs(geo_center_lon * math.cos(geo_center_lat) - geo_center_lon_2 * math.cos(geo_center_lat_2)) <= 0.01:
                # abs(geo_min_lat-geo_min_lat_2) <= 0.1 and \
                # abs(geo_max_lat-geo_max_lat_2) <= 0.1 and \
                # abs(geo_min_lon-geo_min_lon_2) <= 0.1 and \
                # abs(geo_max_lon-geo_max_lon_2) <= 0.1:
                train_examples.append(
                    InputExample(
                        texts=[sentences[j], sentences[i]], 
                        label=1.0
                    ),
                )
    
                train_examples.append(
                    InputExample(
                        texts=[sentences[i], sentences[j]], 
                        label=1.0
                    ),
                )
    
    # Teaching cell role similarity
    for j in range(len(df)):
        for i,row in df.iterrows():
            if set(["neighbor" if cr == "secondary" else cr for cr in row['cell_roles']]) == set(["neighbor" if cr == "secondary" else cr for cr in df.iloc[j]['cell_roles']]):
                train_examples.append(
                    InputExample(
                        texts=[sentences[j], sentences[i]], 
                        label=1.0
                    ),
                )
    
                train_examples.append(
                    InputExample(
                        texts=[sentences[i], sentences[j]], 
                        label=1.0
                    ),
                )
    
    
    # arfcn coverage overlap
    arfcn_example_ct = 0
    for j in range(len(df)):
        for i,row in df.iterrows():
            arfcns_i, arfcns_j = set(row['arfcns']), set(df.iloc[j]['arfcns'])
            if len(arfcns_i) == 0 or len(arfcns_j) == 0:
                continue
            if arfcns_i and arfcns_j and len(arfcns_i & arfcns_j) / min(len(arfcns_i), len(arfcns_j)) > 0.5:
    
                arfcn_example_ct+= 2
                train_examples.append(
                    InputExample(
                        texts=[sentences[j], sentences[i]], 
                        label=1.0
                    ),
                )
    
                train_examples.append(
                    InputExample(
                        texts=[sentences[i], sentences[j]], 
                        label=1.0
                    ),
                )
    
    # band coverage overlap
    band_example_ct = 0
    for j in range(len(df)):
        for i,row in df.iterrows():
            bands_i, bands_j = set(row['bands']), set(df.iloc[j]['bands'])
            if len(bands_i) == 0 or len(bands_j) == 0:
                continue
            if bands_i and bands_j and len(bands_i & bands_j) / min(len(bands_i), len(bands_j)) > 0.5:
                band_example_ct+= 2
                train_examples.append(
                    InputExample(
                        texts=[sentences[j], sentences[i]], 
                        label=1.0
                    ),
                )
    
                train_examples.append(
                    InputExample(
                        texts=[sentences[i], sentences[j]], 
                        label=1.0
                    ),
                )

    # Negative pairs: runs that are clearly dissimilar
    # Criterion 1: passive scanner (quectel, viavi) vs active measurement (nemo, sigcap, gnettrack)
    # passive_tools = {'quectel', 'viavi'}
    # active_tools  = {'nemo', 'sigcap', 'gnettrack_pro'}
    # for j in range(len(df)):
    #     for i, row in df.iterrows():
    #         if i == j: continue
    #         tool_j = df.iloc[j]['source_tool']
    #         tool_i = row['source_tool']
    #         if (tool_j in passive_tools) != (tool_i in passive_tools):
    #             train_examples.append(InputExample(texts=[sentences[j], sentences[i]], label=0.0))
    #             train_examples.append(InputExample(texts=[sentences[i], sentences[j]], label=0.0))

    # Criterion 2: very different signal environments (RSRP mean differs by >15 dBm)
    for j in range(len(df)):
        for i, row in df.iterrows():
            if i == j: continue
            rsrp_j = df.iloc[j]['rsrp_mean']
            rsrp_i = row['rsrp_mean']
            if pd.notna(rsrp_j) and pd.notna(rsrp_i) and abs(float(rsrp_j) - float(rsrp_i)) > 10:
                train_examples.append(InputExample(texts=[sentences[j], sentences[i]], label=0.0))
                train_examples.append(InputExample(texts=[sentences[i], sentences[j]], label=0.0))

    # Criterion 3: one run has GPS, the other doesn't
    for j in range(len(df)):
        for i, row in df.iterrows():
            if i == j: continue
            gps_j = float(df.iloc[j]['gps_coverage_pct'] or 0) > 0.5
            gps_i = float(row['gps_coverage_pct'] or 0) > 0.5
            if gps_j != gps_i:
                train_examples.append(InputExample(texts=[sentences[j], sentences[i]], label=0.0))
                train_examples.append(InputExample(texts=[sentences[i], sentences[j]], label=0.0))

    print(f"Generated {len(train_examples)} training examples (positives + negatives)")
    return train_examples

def analyze_summary_values_nft(row: pd.Series) -> str:
    """Convert a full run summary row into a natural language sentence for MPNet embedding."""
    r = dict(row)
    parts = []
    if r.get('operator'):        parts.append(f"{r['operator']} network")
    if r.get('source_tool'):     parts.append(f"collected with {r['source_tool']}")
    if r.get('mobility'):        parts.append(f"mobility: {r['mobility']}")
    if r.get('network_techs'):   parts.append(f"technologies {r['network_techs']}")
    if r.get('bands'):           parts.append(f"bands {r['bands']}")
    if r.get('cell_roles'):      parts.append(f"cell roles {r['cell_roles']}")
    if r.get('geo_centroid_lat') is not None:
        parts.append(f"location latitude {float(r['geo_centroid_lat']):.3f} longitude {float(r['geo_centroid_lon']):.3f}")
    if r.get('rsrp_mean') is not None:
        parts.append(f"signal strength mean {r['rsrp_mean']} dBm range {r['rsrp_p10']} to {r['rsrp_p90']} dBm")
    if r.get('gps_coverage_pct') is not None:
        parts.append(f"GPS coverage {float(r['gps_coverage_pct']):.0%}")
    if r.get('event_types') and r['event_types'] != '[]':
        parts.append(f"events {r['event_types']}")
    if r.get('handover_count'):  parts.append(f"{r['handover_count']} handovers")
    if r.get('duration_min'):    parts.append(f"duration {r['duration_min']} minutes")
    return '. '.join(parts)


def analyze_summary_values_ft(row: pd.Series) -> str:
    """Convert key summary fields into a natural language sentence for fine-tuned MPNet embedding.
    Uses a focused subset of the most discriminative fields."""
    r = dict(row)
    parts = []
    if r.get('operator'):        parts.append(f"{r['operator']} network")
    if r.get('network_techs'):   parts.append(f"technologies {r['network_techs']}")
    if r.get('bands'):           parts.append(f"bands {r['bands']}")
    if r.get('cell_roles'):      parts.append(f"cell roles {r['cell_roles']}")
    if r.get('geo_centroid_lat') is not None:
        parts.append(f"location latitude {float(r['geo_centroid_lat']):.3f}")
    if r.get('rsrp_mean') is not None:
        parts.append(f"signal strength mean {r['rsrp_mean']} dBm range {r['rsrp_p10']} to {r['rsrp_p90']} dBm")
    if r.get('event_types') and r['event_types'] != '[]':
        parts.append(f"events {r['event_types']}")
    return '. '.join(parts)


# ===================================================================================
# Search functions: non_fine_tuned_search uses MPNet as is, fine_tuned_search uses
# fine tuned version of MPNet to do our search.
# ===================================================================================

def non_fine_tuned_search(summaries_df: pd.DataFrame, query_summary: dict, k: int=1):
    """
    Search using the vanilla MPNet model embeddings.
    """
    summaries_df = pd.concat([summaries_df, pd.DataFrame(query_summary, index=[0])], axis=0).reset_index()
    # print(summaries_df)

    sentences = summaries_df.apply(analyze_summary_values_nft, axis=1).to_list()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)
    embeddings = model.encode(sentences)
    similarities = cos_sim(embeddings, embeddings)

    run_id_index = summaries_df.index[summaries_df['run_id'] == query_summary["run_id"]].tolist()[0]
    top_k = torch.argsort(similarities[run_id_index,:], descending=True)
    # found = False
    print(f'Most similar datasets to query dataset {query_summary["run_id"]} (from highest to lowest):')
    rank = 0
    for j in top_k:
        if summaries_df['run_id'].iloc[int(j)] == query_summary["run_id"]:
            continue
        if rank == k:
            break

        score = similarities[run_id_index, int(j)]
        run_id = summaries_df['run_id'].iloc[int(j)]
    
        print(f"Position {rank+1}: {run_id}/score={score}")
        rank += 1

def fine_tuned_search(summaries_df: pd.DataFrame, query_summary: dict, k: int=1):
    """
    Search using the fine-tuned MPNet model.
    """
    print("Using fine-tuned model")
    # Add our new summary to summaries_df
    summaries_df = pd.concat([summaries_df, pd.DataFrame(query_summary, index=[0])], axis=0).reset_index()

    sentences = summaries_df.apply(analyze_summary_values_ft, axis=1).to_list()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer("./deepjoin_mpnet", device=device) # use fine-tuned model.
    embeddings = model.encode(sentences)
    similarities = cos_sim(embeddings, embeddings)

    run_id_index = summaries_df.index[summaries_df['run_id'] == query_summary["run_id"]].tolist()[0]
    top_k = torch.argsort(similarities[run_id_index,:], descending=True)
    # np.argpartition(similarities[run_id_index,:], -k)[-k-1:-1]
    # found = False
    print(f'Most similar datasets to query dataset {query_summary["run_id"]} (from highest to lowest):')
    rank = 0
    for j in top_k:
        if summaries_df['run_id'].iloc[int(j)] == query_summary["run_id"]:
            continue
        if rank == k:
            break

        score = similarities[run_id_index, int(j)]
        run_id = summaries_df['run_id'].iloc[int(j)]
    
        print(f"Position {rank+1}: {run_id}/score={score}")
        rank += 1

def train_and_save_model(summaries_df: pd.DataFrame, save_path: str = "./deepjoin_mpnet"):
    """Fine-tune MPNet on positive pairs from the lake summaries and save the model."""
    train_examples = fine_tune(summaries_df)
    if not train_examples:
        print("No training examples generated — skipping fine-tuning.")
        return
    print(f"Fine-tuning on {len(train_examples)} training examples...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=device)
    dataloader = DataLoader(train_examples, shuffle=True, batch_size=8)
    loss_fn = losses.CosineSimilarityLoss(model)
    model.fit(train_objectives=[(dataloader, loss_fn)], epochs=4, warmup_steps=10)
    model.save(save_path)
    print(f"Fine-tuned model saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", help="Path to the directory containing the input dataset file.")
    parser.add_argument("-k", help=f"Number of data tables to return (will return top-k results).", default=1, type=int)
    parser.add_argument("-f", help="Use fine-tuned MPNet model for search.", action='store_true')
    parser.add_argument("--train", help="Fine-tune MPNet on lake summaries and save model before searching.", action='store_true')
    args = parser.parse_args()
    run_dict = create_new_seed_and_register(dataset_path=args.dataset)
    longform_metrics, events = canonicalize_new_dataset(run_dict)
    summary_dict = summarize_new_dataset(run_dict, longform_metrics, events)

    if isinstance(longform_metrics, pd.DataFrame):
        print("--> Searching for similar datasets.")

        # Create summary for query table
        summary_dict = summarize_new_dataset(run_dict, longform_metrics, events)

        from pprint import pprint
        print(f"Summary for our query: {pprint(summary_dict)}")

        # Load data lake tables summaries
        with duckdb.connect('lake.db') as con:
            # Execute SQL and fetch results as a list of tuples
            headers = con.table('run_summaries').columns
            # print(f"Headers: {headers}")
            summaries_df = pd.DataFrame(columns=headers)
            results = con.sql("SELECT * FROM run_summaries").fetchall()
            for r in results:
                summaries_df = pd.concat(
                    [
                        summaries_df, 
                        pd.DataFrame(dict(zip(headers, r)), columns=headers, index=[0])
                    ]
                )
            summaries_df = summaries_df.reset_index()
            if args.train:
                train_and_save_model(summaries_df)
            if args.f:
                fine_tuned_search(summaries_df, summary_dict, args.k)
            else:
                non_fine_tuned_search(summaries_df, summary_dict, args.k)
    