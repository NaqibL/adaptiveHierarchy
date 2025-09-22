from src.config import init_bigframes, TAXO_TBL
from src.creative_llm import generate_topic_description
from src.bq_utils import update_descriptions_bulk
import bigframes.pandas as bpd
import pandas as pd

if __name__ == "__main__":
    init_bigframes()
    nodes = bpd.read_gbq(f"SELECT full_path, label, parent_path FROM `{TAXO_TBL}` ORDER BY parent_path, label").to_pandas()
    nodes["description"] = [
        generate_topic_description(r["parent_path"], r["label"]) for _, r in nodes.iterrows()
    ]
    update_descriptions_bulk(nodes, table=TAXO_TBL)
    print(f"Updated descriptions for {len(nodes)} nodes")
