# src/taxonomy_loader.py
from __future__ import annotations
from typing import List
import io, json
import pandas as pd
from google.cloud import bigquery
from .config import PROJECT_ID, DATASET, TAXO_TBL
from .utils_paths import norm_path, split_path, path_prefixes

def load_taxonomy_lines(path: str) -> List[str]:
    paths = set()
    with io.open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s: continue
            p = norm_path(s)
            if p == "/": continue
            for pref in path_prefixes(p):
                paths.add(pref)
    return sorted(paths)

def build_rows(paths: List[str]):
    by_parent = {}
    for p in paths:
        parts = split_path(p)
        parent = "/" if len(parts) == 1 else "/" + "/".join(parts[:-1])
        by_parent.setdefault(parent, []).append(p)
    rows = []
    for p in paths:
        parts = split_path(p)
        label = parts[-1]
        parent = "/" if len(parts) == 1 else "/" + "/".join(parts[:-1])
        siblings = [sp for sp in by_parent.get(parent, []) if sp != p]
        rows.append({
            "full_path": p,
            "label": label,
            "depth": len(parts),
            "parent_path": parent,
            "path_array_json": json.dumps(parts, ensure_ascii=False),
            "siblings_json": json.dumps([split_path(s)[-1] for s in siblings], ensure_ascii=False),
            "description": f"{label}: documents primarily about {label.lower()}.",
        })
    return pd.DataFrame(rows)

def truncate_and_load(df):
    bq = bigquery.Client(project=PROJECT_ID)
    bq.query(f"DROP TABLE IF EXISTS `{TAXO_TBL}`").result()
    bq.load_table_from_dataframe(
        df, TAXO_TBL,
        job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    ).result()
