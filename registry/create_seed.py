from pathlib import Path
import json

import pandas as pd

SEED_PATH    = Path(__file__).parent / "seed.json"
PROJECT_ROOT  = Path(__file__).parent.parent
DATA_ROOT     = PROJECT_ROOT / "CS 6964 data dump"
REGISTRY_PATH = PROJECT_ROOT / "registry" / "registry.json"
CANONICAL_DIR = PROJECT_ROOT / "canonical"

# Add per-tool schema definitions.
# Only add absolutely required columns to detect tool type.

tool_schemas = {
    "nemo": ['Event name','Time','Measured System', 'RSRP (LTE pcell)'], # to differentiate between metrics and GPS.
    "sigcap": ['sigcap_ver'],
    "gnettrack_pro": ['CGI', 'EVENT', 'EVENTDETAILS'],
    "quectel": ['squal/scs'],
    "viavi": ['Preamp 1']
}

operators = {
    "T-Mobile": {
        "mcc": 310,
        "mnc": 260,
    },
    "Verizon": {
        "mcc": 311,
        "mnc": 480,
    },
    "AT&T": {
        "mcc": 310,
        "mnc": 410,
    },
}

networktech_synonyms = {
    "5G": "NR",
    "4G": "LTE"
}

def main():

    seed = {"runs": []}
    base_dir = Path(DATA_ROOT)
    for subdir in base_dir.iterdir():
        if subdir.is_dir():
            file_directory = str(subdir).split("/")[-1]
            base_path = str(subdir)
            source_tool = ""
            found = []
            has_gps = False
            has_events = False
            operator = ""
            network_tech = []
            date = "2025-11-04" # this does not matter for accuracy, merely for GPS-metrics sync.
            gps_file = None
            metrics_file = None
            for file in subdir.glob("*"):
                if "query" in str(file):
                    # This is a query data directory. Do not create seeds for it.
                    continue
                file_directory = str(file).split("/")[-2]
                file_name = str(file).split("/")[-1]
                if ".gpx" in str(file):
                    has_gps = True
                    gps_file = file_name
                    found.append('gps')
                    continue

                if "gnet" in str(file):
                    # needs a special delimiter.
                    file_df = pd.read_csv(str(file), delimiter="\t")
                    print(file_df.columns)
                elif ".csv" in str(file):
                    file_df = pd.read_csv(str(file))
                else:
                    continue

                if "gps" not in found:
                    if "latitude" in [c.lower() for c in list(file_df.columns)]:
                        has_gps = True
                        gps_file = file_name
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
                            metrics_file = file_name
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
                date = "2025-11-04"
                
            if not metrics_file:
                continue
            if not gps_file:
                seed["runs"].append({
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
                })
            elif "gpx" in gps_file:
                seed["runs"].append({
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
                })
            else:
                seed["runs"].append({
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
                })

    with open(SEED_PATH, "w") as f:
        json.dump(seed, f, indent=2, default=str)


if __name__ == "__main__":
    main()