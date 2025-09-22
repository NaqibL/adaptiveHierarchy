# src/debug_tools.py
from __future__ import annotations
from .embeddings import ensure_doc_embedding, ensure_node_context_embedding, ancestors_of, cosine_sim
from .config import TAXO_TBL

def probe_similarity_chain(doc_text: str, full_path: str, table: str = TAXO_TBL):
    doc_vec = ensure_doc_embedding(doc_text)
    chain = ancestors_of(full_path)
    prev = 0.0
    print(f"\n=== Probe chain for {full_path} ===")
    for i, p in enumerate(chain, 1):
        node_vec = ensure_node_context_embedding(p, table=table)
        sim = cosine_sim(doc_vec, node_vec)
        gain = sim - prev
        print(f"  L{i} {p}  sim={sim:.3f}  gain={gain:.3f}")
        prev = sim
