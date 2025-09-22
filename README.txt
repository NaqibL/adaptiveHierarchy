Repo structure. query_test is used for testing
├─ src/
│  ├─ bq_utils.py            # thin helpers around BigQuery/BigFrames load & query
│  ├─ config.py              # project-wide constants, BigFrames init, table names
│  ├─ creative_llm.py        # LLM calls: categorize, generate child, describe topic, append_topic
│  ├─ debug_tools.py         # trace/printer helpers; write traces locally if needed
│  ├─ embeddings.py          # on-the-fly embeddings via BigFrames ML.GENERATE_EMBEDDING
│  ├─ query_router.py        # expand query → embed → find closest taxonomy nodes → run filtered search
│  ├─ taxonomy_loader.py     # parse taxonomy.txt → build nodes → write to `taxonomy_nodes`
│  ├─ utils_paths.py         # path helpers: normalize, split, parent, etc.
│  └─ walk_single.py         # (single path) + writers to doc_tags tables (v1 & v2)
│
└─ scripts/
   ├─ Tagging.py           # run the walker over N docs → write doc_tags_adaptive_2
   ├─ Text-tagging.py          # run the walker over a single ad-hoc text → print trace / file
   ├─ Query.py          # demonstrate query → tag-filtered semantic retrieval
   ├─ refresh_descriptions.py# (re)generate descriptions for nodes and embed them
   └─ seed_taxonomy.py       # load taxonomy.txt → create/replace taxonomy_nodes
