# src/query_router.py
from __future__ import annotations
from typing import List, Dict, Any, Optional
import re, json, hashlib

import bigframes.pandas as bpd
import bigframes.bigquery as bbq
import bigframes.ml.llm as bf_llm
import pandas as pd

# Optional LLM expansion (set to False to skip)
USE_LLM_EXPAND = False

# If you DO want expansion, configure Vertex:
# from vertexai import init as vertexai_init
# from vertexai.generative_models import GenerativeModel, GenerationConfig
# VERTEX_PROJECT = "bigquery-ai-project-471013"
# VERTEX_LOCATION = "us-central1"
# EXPAND_MODEL = "gemini-2.0-flash-001"

def _sanitize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def _temp_nodes_table_name(project_id: str, dataset: str) -> str:
    # Deterministic name per dataset; safe to overwrite
    h = hashlib.md5(f"{project_id}.{dataset}".encode("utf-8")).hexdigest()[:10]
    return f"{project_id}.{dataset}._tmp_taxo_nodes_search_{h}"

def _maybe_expand_query(text: str) -> str:
    if not USE_LLM_EXPAND:
        return text
    try:
        # vertexai_init(project=VERTEX_PROJECT, location=VERTEX_LOCATION)
        # model = GenerativeModel(EXPAND_MODEL)
        # cfg = GenerationConfig(temperature=0.2, max_output_tokens=120)
        prompt = f"""Rewrite the user query into 2-3 alternative phrasings and a short keyword list.
Return strict JSON:
{{
  "paraphrases": ["...", "..."],
  "keywords": ["...", "..."]
}}
User query: "{text[:500]}" """
        # resp = model.generate_content(prompt, generation_config=cfg)
        # raw = resp.text or ""
        raw = ""  # <- if you enable Vertex above, use resp.text here
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return text
        data = json.loads(m.group(0))
        paras = " ".join(data.get("paraphrases", [])[:3])
        keys  = " ".join(data.get("keywords", [])[:6])
        combined = " ".join([text, paras, keys]).strip()
        return combined if combined else text
    except Exception:
        return text

def suggest_taxo_nodes_for_query(
    query_text: str,
    *,
    project_id: str,
    dataset: str,
    taxo_table: str = "taxonomy_nodes",     # expects columns: full_path, label, description
    k: int = 5,
) -> List[Dict[str, Any]]:
    """
    1) (Optional) LLM-expand the user query.
    2) Embed the query with BigFrames TextEmbeddingGenerator (text-embedding-005).
    3) Build a search table of taxonomy nodes with a 'search_text' (path + label + description),
       embed it on the fly (BigFrames), materialize to a temp table.
    4) Run bbq.vector_search (COSINE) and return top-k nodes with similarity.
    """
    query_text = _sanitize(query_text)
    if not query_text:
        return []

    # ---- 1) Expand (optional) ----
    expanded = _maybe_expand_query(query_text)

    # ---- 2) Query embedding ----
    gen = bf_llm.TextEmbeddingGenerator(model_name="text-embedding-005")
    qdf = bpd.DataFrame({"content": [expanded]})
    qout = gen.predict(qdf[["content"]]).to_pandas()  # cols: content, ml_generate_embedding_result, ...
    q_emb = qout.loc[0, "ml_generate_embedding_result"]
    qvec = bpd.DataFrame({"q_embedding": [q_emb]})

    # ---- 3) Load nodes and embed search_text ----
    # Compose a compact search string (full_path + label + description).
    nodes = bpd.read_gbq(f"""
        SELECT
          full_path,
          label,
          COALESCE(description, "") AS description,
          CONCAT(full_path, " — ", label, ": ", description) AS search_text
        FROM `{project_id}.{dataset}.{taxo_table}`
    """)
    if len(nodes) == 0:
        return []

    # Embed the nodes with BigFrames
    gen_nodes = bf_llm.TextEmbeddingGenerator(model_name="text-embedding-005")
    node_embs = gen_nodes.predict(nodes[["search_text"]])  # BigFrames DF: search_text, ml_generate_embedding_result, ...
    # Join embeddings back to the node rows
    # Join embeddings back to the node rows
    nodes_with_emb = nodes.join(node_embs[["ml_generate_embedding_result"]])

    # ✅ Fix: no inplace
    nodes_with_emb = nodes_with_emb.rename(
        columns={"ml_generate_embedding_result": "embedding"}
    )

    # Materialize as a temp table so bbq.vector_search can use it reliably
    tmp_tbl = _temp_nodes_table_name(project_id, dataset)
    nodes_with_emb[["full_path", "label", "description", "embedding"]].to_gbq(
        tmp_tbl, if_exists="replace"
    )

    # ---- 4) Vector search (brute-force) ----
    hits = bbq.vector_search(
        base_table=tmp_tbl,
        column_to_search="embedding",
        query=qvec,
        query_column_to_search="q_embedding",
        top_k=max(1, int(k)),
        distance_type="cosine",
    ).to_pandas()  # has: full_path, label, description, distance, etc.

    # Convert to similarity and return compact results
    out = []
    for _, row in hits.iterrows():
        sim = 1.0 - float(row["distance"])
        out.append({
            "full_path": row["full_path"],
            "label": row["label"],
            "similarity": round(sim, 4),
            "why": row.get("description", "")[:240],  # short description as justification
        })

    # Optional: cleanup temp table on your own schedule
    return out


def _sql_str_list(values: list[str]) -> str:
    """Turn ['a','b'] into ('a','b') with proper escaping for SQL."""
    safe_vals = []
    for v in values:
        if not v:
            continue
        escaped = v.replace("'", "''")   # escape single quotes
        safe_vals.append(f"'{escaped}'")
    return "(" + ", ".join(safe_vals) + ")" if safe_vals else "(NULL)"



def _embed_query(text: str) -> list[float]:
    """One-off embedding for the user query using Vertex AI via BigFrames."""
    gen = bf_llm.TextEmbeddingGenerator(model_name="text-embedding-005")
    df = bpd.DataFrame({"content": [text]})
    out = gen.predict(df[["content"]]).to_pandas()
    return list(out.loc[0, "ml_generate_embedding_result"])


def run_tag_filtered_semantic_query(
    question: str,
    *,
    project_id: str,
    dataset: str,
    docs_table: str,              # can be "ag_news_with_emb" OR "dataset1.ag_news_with_emb" OR "project.dataset.table"
    tags_table: str = "doc_tags_adaptive_2",
    taxo_table: str = "taxonomy_nodes",
    k_nodes: int = 5,
    k_docs: int = 10,
) -> dict:

    nodes = suggest_taxo_nodes_for_query(
        query_text=question,
        project_id=project_id,
        dataset=dataset,
        taxo_table=taxo_table,
        k=k_nodes,
    )
    if not nodes:
        return {"used_nodes": [], "results": []}

    used_paths = [n["full_path"] for n in nodes]
    used_nodes = nodes

    # Use the safe FQ helper
    docs_fqn = _fq_table(project_id, dataset, docs_table)
    tags_fqn = _fq_table(project_id, dataset, tags_table)

    paths_sql = _sql_str_list(used_paths)

    filtered_sql = f"""
      WITH cand_ids AS (
        SELECT DISTINCT id
        FROM {tags_fqn}
        WHERE tag_full_path IN {paths_sql}
      )
      SELECT d.id, d.text, d.embedding
      FROM {docs_fqn} AS d
      JOIN cand_ids AS c
      ON CAST(d.id AS STRING) = CAST(c.id AS STRING)
    """
    filtered = bpd.read_gbq(filtered_sql)
    if len(filtered) == 0:
        return {"used_nodes": used_nodes, "results": []}

    # Embed the query and search
    q_emb = _embed_query(question)
    qvec = bpd.DataFrame({"q_embedding": [q_emb]})

    # For to_gbq, pass bare FQN (no backticks)
    tmp_tbl = f"{project_id}.{dataset}._tmp_query_candidates"
    filtered[["id", "text", "embedding"]].to_gbq(tmp_tbl, if_exists="replace")

    hits = bbq.vector_search(
        base_table=tmp_tbl,
        column_to_search="embedding",
        query=qvec,
        query_column_to_search="q_embedding",
        top_k=max(1, int(k_docs)),
        distance_type="cosine",
    ).to_pandas()

    results = []
    for _, r in hits.iterrows():
        sim = 1.0 - float(r["distance"])
        results.append({
            "id": r.get("id"),
            "text": (r.get("text") or "")[:500],
            "distance": float(r["distance"]),
            "similarity": round(sim, 4),
        })

    return {"used_nodes": used_nodes, "results": results}


def _fq_table(project_id: str, dataset: str, table: str) -> str:
    """
    Return a backticked fully-qualified table:
      - "table" -> `project.dataset.table`
      - "dataset.table" -> `project.dataset.table`
      - "project.dataset.table" -> `project.dataset.table`
    """
    parts = table.replace("`", "").split(".")
    if len(parts) == 1:
        # table
        return f"`{project_id}.{dataset}.{parts[0]}`"
    if len(parts) == 2:
        # dataset.table
        return f"`{project_id}.{parts[0]}.{parts[1]}`"
    # already fully qualified
    return f"`{parts[0]}.{parts[1]}.{parts[2]}`"

