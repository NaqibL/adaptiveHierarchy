from src.config import init_bigframes, TAXO_TBL
from src.taxonomy_loader import load_taxonomy_lines, build_rows, truncate_and_load

if __name__ == "__main__":
    init_bigframes()
    paths = load_taxonomy_lines("taxonomy.txt")
    df = build_rows(paths)
    truncate_and_load(df)
    print(f"Seeded {len(df)} nodes into {TAXO_TBL}")
