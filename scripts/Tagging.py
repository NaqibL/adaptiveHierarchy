# scripts/pilot_tag.py
import traceback
import logging
from pathlib import Path

from src.config import init_bigframes, PROJECT_ID, DATASET, DOCS_TBL
from src.walk_single import walk_single_path, print_trace_simple, explode_tags_for_result, write_doc_tags_normalized
import bigframes.pandas as bpd
import pandas as pd

LIMIT = 10
INCLUDE_ANCESTORS = True
FAIL_LOG_CSV = "pilot_failures.csv"   # set to None to skip writing

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

def process_one_row_safe(row) -> tuple[list[dict], dict|None]:
    """Run the walk for a single doc and return (tag_rows, error_info)."""
    try:
        res = walk_single_path(doc_id=row["id"], doc_text=row["text"])
        print(f"\n=== Doc id={row['id']} ===")
        print_trace_simple(res)

        rows = explode_tags_for_result(res, include_ancestors=INCLUDE_ANCESTORS)
        return rows, None
    except Exception as e:
        # capture a compact traceback line
        tb = traceback.format_exc(limit=3)
        err = {"id": str(row.get("id")), "error": repr(e), "traceback": tb}
        logging.error("Failed on doc id=%s: %r", row.get("id"), e)
        logging.debug(tb)
        return [], err

if __name__ == "__main__":
    init_bigframes()

    q = f"SELECT id, text FROM `{DOCS_TBL}` LIMIT {LIMIT}"
    docs = bpd.read_gbq(q).to_pandas()

    all_rows: list[dict] = []
    failures: list[dict] = []

    for _, r in docs.iterrows():
        rows, err = process_one_row_safe(r)
        if rows:
            all_rows.extend(rows)
        if err:
            failures.append(err)
            # continue to the next doc automatically

    # write successes
    if all_rows:
        write_doc_tags_normalized(all_rows)
        print(f"\nWrote {len(all_rows)} tag rows to {PROJECT_ID}.{DATASET}.doc_tags_adaptive_2")
    else:
        print("\nNo accepted tags to write (check thresholds or input docs).")

    # report failures
    if failures:
        print(f"\n❗ {len(failures)} document(s) failed.")
        if FAIL_LOG_CSV:
            df_fail = pd.DataFrame(failures)
            Path(FAIL_LOG_CSV).parent.mkdir(parents=True, exist_ok=True)
            df_fail.to_csv(FAIL_LOG_CSV, index=False)
            print(f"Saved failure details to {FAIL_LOG_CSV}")
    else:
        print("\n✅ All documents processed without fatal errors.")
