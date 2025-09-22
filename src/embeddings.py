# src/embeddings.py
from __future__ import annotations
from typing import List
import numpy as np
import bigframes.pandas as bpd
import bigframes.ml.llm as bf_llm
from .config import EMBED_MODEL, TAXO_TBL, PROJECT_ID, DATASET
from .utils_paths import split_path
from .bq_utils import fetch_node_descriptions

# Singleton embedder
_EMB = None
def get_embedder():
    global _EMB
    if _EMB is None:
        _EMB = bf_llm.TextEmbeddingGenerator(model_name=EMBED_MODEL)
    return _EMB

def cosine_sim(a: List[float], b: List[float]) -> float:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0
    return float(np.dot(va, vb) / denom)

def ancestors_of(full_path: str) -> list[str]:
    segs = split_path(full_path)
    return ["/" + "/".join(segs[:i]) for i in range(1, len(segs)+1)]

def node_context_repr(full_path: str, table: str = TAXO_TBL) -> str:
    chain = ancestors_of(full_path)
    descs = fetch_node_descriptions(chain, table=table)
    lines = [f"Path: {full_path}"]
    for i, p in enumerate(chain, 1):
        label = split_path(p)[-1] if split_path(p) else "/"
        desc  = (descs.get(p) or "").strip()
        lines.append(f"Level {i} • {label}: {desc}")
    return "\n".join(lines)

def embed_text(text: str) -> list[float]:
    gen = get_embedder()
    pdf = gen.predict(bpd.DataFrame({"content": [text]})[["content"]]).to_pandas()
    return list(pdf.loc[0, "ml_generate_embedding_result"])

def ensure_doc_embedding(text: str) -> list[float]:
    return embed_text(text)

def ensure_node_context_embedding(full_path: str, table: str = TAXO_TBL) -> list[float]:
    return embed_text(node_context_repr(full_path, table=table))
