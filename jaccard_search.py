import pandas as pd
from pathlib import Path
from datasketch import MinHash, MinHashLSH
import argparse

DATA_DIR = "./CS 6964 data dump/"

def build_profiles():

    profiles = {}

    # Build profiles per column to store their set values
    for file in Path(DATA_DIR).rglob("*.csv"):
        if "query" in str(file):
            continue
        df = pd.read_csv(str(file))
        profile_key = str(file).split('/')[-1].replace('.csv', '')
        profiles[profile_key] = {}
        for column in list(df.columns):
            set_of_column_values = set(df[column].astype(str).value_counts().index)
            profiles[profile_key][column] = set_of_column_values

    return profiles

def build_minhash(col_values, num_perm=128):
    m = MinHash(num_perm=num_perm)
    for v in col_values:
        m.update(v.encode('utf8'))
    return m

def build_lsh_minhash(profiles: dict):
    # function to build a minhash per column set of values.

    # build minhashes
    column_minhashes = {}

    for dataset in profiles:
        for col in profiles[dataset]:
            col_values = profiles[dataset][col]
            mh = build_minhash(col_values)
            column_minhashes[(dataset, col)] = mh

    # add each column's minhashes to our LSH structure
    lsh = MinHashLSH(threshold=0.1, num_perm=128)

    # each key here is (dataset, column_name)
    for key, col_minhash in column_minhashes.items():
        lsh.insert(key, col_minhash)

    return lsh

def main():
    parser = argparse.ArgumentParser()
    scenarios = [ 'S1', 'S2','S3','S4']
    parser.add_argument("--scenario", help="Choose from S1,S2,S3,S4.")
    args = parser.parse_args()
    if args.scenario not in scenarios:
        raise ValueError(f"Scenario not supported. Please select one of {scenarios}.")

    profiles = build_profiles()
    lsh = build_lsh_minhash(profiles)

    def build_query_minh(search_columns: dict):
        # build minhashes
        all_matches = []
        query_column_minhashes = {}

        for dataset in query_profiles:
            for col in query_profiles[dataset]:
                col_values = query_profiles[dataset][col]
                mh = build_minhash(col_values)
                query_column_minhashes[(dataset, col)] = mh

        for key, qcol_minhash in query_column_minhashes.items():
            if key[0] not in search_columns:
                continue
            if key[1] != search_columns[key[0]]:
                continue
            matches = lsh.query(qcol_minhash)
            all_matches.append(matches)

        return all_matches
            

    query_profiles = {}
    # Build query profiles per column to store their set values
    for file in Path(DATA_DIR).rglob("*"):
        if "query" not in str(file):
            continue
        try:
            if 'gnet' in str(file):
                df = pd.read_csv(str(file), sep='\t')
            else:
                df = pd.read_csv(str(file))
        except Exception:
            continue
        profile_key = str(file).split('/')[-1].replace('.csv', '').replace('.txt', '')
        query_profiles[profile_key] = {}
        for column in list(df.columns):
            set_of_column_values = set(df[column].astype(str).value_counts().index)
            query_profiles[profile_key][column] = set_of_column_values

    match args.scenario:
        case "S1":
            search_columns = {
                'cellular': 'band*',
            }

            matches = build_query_minh(search_columns)

            print(matches)
        case "S2":
            search_columns = {
                'verizon_dl_drive_nemo_data_march1': 'Channel frequency',
            }
    

            matches = build_query_minh(search_columns)

            print(matches)
        case "S3":
            search_columns = {
                'Save_oct22_cbrs_drivetestL': 'PCI',
            }

            matches = build_query_minh(search_columns)

            print(matches)
        case "S4":
            search_columns = {
                'gnet-T-Mobile_2026.03.28_05.14.11': 'BAND'
            }

            matches = build_query_minh(search_columns)

            print(matches)

if __name__ == "__main__":
    main()