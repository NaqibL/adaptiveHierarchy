# scripts/query_test.py
from src.config import init_bigframes, PROJECT_ID, DATASET, DOCS_TBL
from src.query_router import run_tag_filtered_semantic_query

if __name__ == "__main__":
    init_bigframes()

    question = "What news do you have regarding the Middle East?"
    out = run_tag_filtered_semantic_query(
        question,
        project_id=PROJECT_ID,
        dataset=DATASET,
        docs_table=DOCS_TBL,               
        tags_table="doc_tags_adaptive_2",
        taxo_table="taxonomy_nodes",
        k_nodes=5,
        k_docs=10,
    )

    print("\nNodes used:")
    for n in out["used_nodes"]:
        print(f"- {n['full_path']}  (sim≈{n['similarity']})")

    print("\nTop docs:")
    for i, r in enumerate(out["results"], 1):
        print(f"{i:>2}. id={r['id']}  sim={r['similarity']}")
        print("    ", r["text"].replace("\n", " ")[:200], "…")
    
    print(out["results"])
