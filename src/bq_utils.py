# src/bq_utils.py
from __future__ import annotations
from typing import List, Dict
import bigframes.pandas as bpd
from google.cloud import bigquery
from .config import PROJECT_ID, DATASET, TAXO_TBL
from .utils_paths import escape_sql, norm_path, split_path

def fetch_children_minimal(parent_path: str, table: str = TAXO_TBL) -> List[Dict[str, str]]:
    q = f"""
      SELECT label, full_path
      FROM `{table}`
      WHERE parent_path = '{escape_sql(parent_path)}'
      ORDER BY label
    """
    pdf = bpd.read_gbq(q).to_pandas()
    return [{"label": r["label"], "full_path": r["full_path"]} for _, r in pdf.iterrows()]

def fetch_sibling_labels(parent_path: str, table: str = TAXO_TBL) -> List[str]:
    q = f"""
      SELECT label
      FROM `{table}`
      WHERE parent_path = '{escape_sql(parent_path)}'
      ORDER BY label
    """
    pdf = bpd.read_gbq(q).to_pandas()
    return [str(x) for x in pdf["label"].tolist()] if not pdf.empty else []

def fetch_node_descriptions(paths: List[str], table: str = TAXO_TBL) -> dict[str, str]:
    if not paths:
        return {}
    in_list = ",".join(f"'{escape_sql(p)}'" for p in paths)
    q = f"""
      SELECT full_path, description
      FROM `{table}`
      WHERE full_path IN ({in_list})
    """
    pdf = bpd.read_gbq(q).to_pandas()
    out = {str(r["full_path"]): str(r["description"]) for _, r in pdf.iterrows()}
    for p in paths:
        out.setdefault(p, p)  # fallback
    return out

def truncate_table(table: str = TAXO_TBL):
    bq = bigquery.Client(project=PROJECT_ID)
    bq.query(f"TRUNCATE TABLE `{table}`").result()

def update_descriptions_bulk(df_with_desc, table: str = TAXO_TBL):
    tmp = f"{PROJECT_ID}.{DATASET}._tmp_taxo_descs"
    bq = bigquery.Client(project=PROJECT_ID)
    bq.load_table_from_dataframe(
        df_with_desc[["full_path", "description"]], tmp,
        job_config=bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    ).result()
    bq.query(f"""
      MERGE `{table}` AS T
      USING `{tmp}` AS S
      ON T.full_path = S.full_path
      WHEN MATCHED THEN UPDATE SET T.description = S.description
    """).result()
    bq.delete_table(tmp, not_found_ok=True)

def fetch_node_description(full_path: str, table: str = TAXO_TBL) -> str:
    q = f"""
      SELECT description FROM `{table}`
      WHERE full_path = '{escape_sql(full_path)}' LIMIT 1
    """
    pdf = bpd.read_gbq(q).to_pandas()
    return (str(pdf.iloc[0]["description"]) if not pdf.empty else full_path)

def fetch_chain_descriptions(full_path: str, table: str = TAXO_TBL) -> list[tuple[str, str]]:
    """Returns [(path, description), ...] for all ancestors including the node."""
    parts = split_path(full_path)
    chain = ["/" + "/".join(parts[:i]) for i in range(1, len(parts)+1)]
    descs = fetch_node_descriptions(chain, table=table)
    return [(p, descs.get(p, p)) for p in chain]

