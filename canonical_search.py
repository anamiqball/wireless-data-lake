"""
Given a (dataset,column) pair, search for the top-k most relevant datasets in the lake.

The process:
1. Register and canonicalize dataset
2. Do a column-join-oriented search using Jaccard similarity.
"""
from canonicalize import *
from registry.create_seed import tool_schemas, networktech_synonyms
from registry.scanner import scan_file

from pathlib import Path
from pprint import pprint
import argparse

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# PROJECT_ROOT  = Path(__file__).parent
# DATA_ROOT     = PROJECT_ROOT
# REGISTRY_PATH = PROJECT_ROOT / "registry" / "registry.json"
# CANONICAL_DIR = PROJECT_ROOT / "canonical"

def jaccard(x, y):
    return len(x & y)/len(x | y)

def create_new_seed_and_register(dataset_path: str, column: str):

    # FIRST: seed gen
    source_tool = ""
    found = []
    has_gps = False
    has_events = False
    operator = ""
    network_tech = []
    date = ""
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
            file_df = pd.read_csv(str(file), delimiter="\t")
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
        if run["run_id"] == "viavi_cbrs_oct22":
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



def search(query_table: pd.DataFrame, query_column: pd.Series, k: int = 1):
    top1_col = None
    top1_df = None
    top1_score = 0
    results = {}
    for file in Path("canonical/").rglob("*.parquet"):
        results[str(file)] = {} # results for sim score with query column.
        if "venv" in str(file) or "query" in str(file):
            continue
        table_df = pd.read_parquet(file)
        for col in table_df.columns:
            sim_score = jaccard(set(table_df[col].dropna()), set(query_table[query_column].dropna()))
            results[str(file)][col] = sim_score
            if sim_score > top1_score:
                top1_score = sim_score
                top1_col = col
                top1_df = table_df

    # print(f'Top 1 column: {top1_col}, top 1 df:\n')
    # if isinstance(top1_df, pd.DataFrame):
    #     print(top1_df.head())

    sim_scores = {}
    for file in results:
        f = str(file)
        try:
            most_similar_column = sorted(results[file].items(), key=lambda x: float(x[1]))[-1]
        except Exception:
            continue
        sim_scores[f'{f}:{most_similar_column[0]}'] = {
            "score": most_similar_column[1],
            "column_values": list(pd.read_parquet(f)[most_similar_column[0]].value_counts().index)
        }

    sorted_sim_scores = sorted(sim_scores.items(), key=lambda x: x[1]['score'], reverse=True)[:k]
    return sorted_sim_scores # each element is (column, score)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    accepted_columns = ["arfcn", "pci", "band", "cell_role", "network_tech"]
    parser.add_argument("--dataset", help="Path to the directory containing the input dataset file.")
    parser.add_argument("--column", help=f"Column in dataset to use as query to search. Choose from: {accepted_columns}")
    parser.add_argument("-k", help=f"Number of best (joinable) columns to return (will return top-k results).", default=1, type=int)
    args = parser.parse_args()
    if args.column not in accepted_columns:
        raise ValueError(f"ERROR: Provided --column arg is not part of accepted columns. Choose one from {accepted_columns}.")
    run_dict = create_new_seed_and_register(dataset_path=args.dataset, column=args.column)
    longform_metrics, events = canonicalize_new_dataset(run_dict) 

    print(f"Search column's values: {list(longform_metrics[args.column].value_counts().index)}")

    if isinstance(longform_metrics, pd.DataFrame):
        print("--> Searching")
        pprint(search(longform_metrics, args.column, args.k))
    