# src/config.py
from __future__ import annotations
import os
import bigframes.pandas as bpd

DEBUG_SHOW_DESCRIPTIONS = True     # print ancestor descriptions used for scoring
DEBUG_DOC_SNIPPET_CHARS = 1000000      # how much of doc text to print (set 0 to disable)


# Pull from env if available; otherwise hardcode
PROJECT_ID  = os.getenv("PROJECT_ID", "bigquery-ai-project-471013")
DATASET     = os.getenv("DATASET", "dataset1")
BQ_LOCATION = os.getenv("BQ_LOCATION", "US")

# Vertex / LLM
VERTEX_LOC  = os.getenv("VERTEX_LOC", "us-central1")
LLM_MODEL   = os.getenv("LLM_MODEL", "gemini-2.0-flash-001")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-005")

# Tables
TAXO_TBL    = f"{PROJECT_ID}.{DATASET}.taxonomy_nodes"
DOCS_TBL    = f"{PROJECT_ID}.{DATASET}.ag_news_with_emb"
TAGS_TBL    = f"{PROJECT_ID}.{DATASET}.doc_tags_adaptive"
WIKIDOCS_TBL    = f"{PROJECT_ID}.{DATASET}.wiki_docs"

# Thresholds
CUM_MIN_GAIN = float(os.getenv("CUM_MIN_GAIN", "0.12"))
MAX_DEPTH    = int(os.getenv("MAX_DEPTH", "5"))

# --- Confidence-driven walk thresholds ---
MIN_CONF_GAIN       = 0.05   # require this confidence lift to descend
CUM_MIN_CONF_GAIN   = 0.15   # total confidence lift required to accept final tag
ABSTAIN_BAR         = 0.45   # if top confidence < this, treat as “no good fit” → try generate
MIN_SIM_BAR         = 0.33   # semantic plausibility guardrail for the chosen child
MIN_SIM_DELTA       = 0.005   # require a tiny sim improvement vs parent to avoid drift

# (existing) keep these for guardrails / embeddings
MIN_GAIN            = 0.03   # you can keep or set lower; now it’s just a backup


def init_bigframes():
    bpd.options.bigquery.project  = PROJECT_ID
    bpd.options.bigquery.location = BQ_LOCATION
    bpd.options.display.progress_bar = None
