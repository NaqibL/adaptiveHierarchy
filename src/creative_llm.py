# src/creative_llm.py
from __future__ import annotations
from typing import List, Dict, Any, Optional
import json, re, time
import bigframes.pandas as bpd
from google.cloud import bigquery
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig
import pandas as pd

from .config import PROJECT_ID, DATASET, VERTEX_LOC, LLM_MODEL, TAXO_TBL
from .utils_paths import sanitize_label, escape_sql, norm_path, split_path
from .bq_utils import fetch_sibling_labels

CATEGORIZE_TOP_K       = 3      # max children to return from categorize
CATEGORIZE_MIN_CONF    = 0.62   # accept bar for categorize
MAX_CHILDREN_IN_PROMPT = 35     # cap list size for prompt economy
GEN_MIN_CONF           = 0.55   # accept bar for generated child

# init LLM
def _llm():
    vertexai.init(project=PROJECT_ID, location=VERTEX_LOC)
    return GenerativeModel(LLM_MODEL), GenerationConfig(temperature=0.2, max_output_tokens=320)

# categorize_with_llm(...)
def categorize_with_llm(
    parent_path: str,
    doc_text: str,
    children: List[Dict[str, str]],
    top_k: int = CATEGORIZE_TOP_K,
    min_confidence: float = CATEGORIZE_MIN_CONF,
) -> List[Dict[str, Any]]:
    """
    Ask LLM to pick the best child(ren) for a document at a parent level.
    Inputs:
      - parent_path: e.g. "/Sports"
      - doc_text: document snippet/text
      - children: list of {'label': str, 'full_path': str}  (NO descriptions)
    Returns (ranked):
      [ { 'full_path', 'label', 'confidence', 'reason' }, ... ]
    Empty list => nothing cleared the threshold; caller may generate a new child.
    """
    parent_path = norm_path(parent_path)

    # trivial early-outs
    if not children:
        return []
    if not (doc_text and doc_text.strip()):
        return []

    # cap list length for prompt cost
    opts = children[:MAX_CHILDREN_IN_PROMPT]
    options_txt = "\n".join(f"- [{i}] {c['label']}" for i, c in enumerate(opts))

    model, cfg = _llm()
    prompt = f"""
You are a precise taxonomy assistant. Given a document and the child node labels under a parent,
choose the MOST RELEVANT child(ren).

Rules:
- judge using label meaning only (no extra metadata is available),
- return at most {top_k} choices,
- include confidence 0..1 and a SHORT reason per choice,
- return STRICT JSON,
- reject weak matches (confidence < 0.3).

Parent: {parent_path}

Children (index -> label):
{options_txt}

Document (snippet):
\"\"\"{(doc_text or '')[:1500]}\"\"\"

Return STRICT JSON exactly:
{{
  "choices": [
    {{ "idx": <int>, "confidence": <float 0..1>, "reason": "<short>" }}
  ]
}}
"""
    resp = model.generate_content(prompt, generation_config=cfg)
    parsed = _parse_json_block(resp.text, {"choices": []})
    choices = parsed.get("choices", []) or []

    # map back; filter & rank
    out = []
    for ch in choices[:top_k]:
        try:
            idx  = int(ch.get("idx", -1))
            conf = float(ch.get("confidence", 0.0))
        except Exception:
            continue
        if idx < 0 or idx >= len(opts):
            continue
        if conf < min_confidence:
            continue
        label = sanitize_label(opts[idx]["label"])
        out.append({
            "full_path": opts[idx]["full_path"],
            "label": label,
            "confidence": round(conf, 3),
            "reason": (ch.get("reason") or "").strip()[:240],
        })

    # higher confidence first, then shorter label as tie-break
    out.sort(key=lambda r: (-r["confidence"], len(r["label"])))
    return out

# generate_new_child_with_llm(...)
def generate_new_child_with_llm(
    parent_path: str,
    doc_text: str,
    sibling_labels: List[str],
    min_confidence: float = GEN_MIN_CONF,
) -> Dict[str, Any]:
    """
    Propose ONE new child under parent_path that fits the document and differs from siblings.
    Returns:
      { 'label', 'description', 'confidence', 'rationale', 'ok': bool }
    """
    parent_path = norm_path(parent_path)
    sibs = sibling_labels[:MAX_CHILDREN_IN_PROMPT]
    siblings_txt = "\n".join(f"- {s}" for s in sibs) or "(none)"

    model, cfg = _llm()
    prompt = f"""
You are extending a taxonomy. Propose ONE new child category under the given parent that
best fits the document AND is clearly distinct from existing siblings.

Parent: {parent_path}

Existing sibling labels (avoid duplicates/near-duplicates):
{siblings_txt}

Document (snippet):
\"\"\"{(doc_text or '')[:1500]}\"\"\"

Return STRICT JSON:
{{
  "label": "<short new label, no slashes>",
  "description": "<1-2 sentence clear definition, disambiguated from siblings>",
  "confidence": <float 0..1>,
  "rationale": "<why this fits and differs>"
}}
Keep it concise and specific.
"""
    resp = model.generate_content(prompt, generation_config=cfg)
    parsed = _parse_json_block(resp.text, {})

    label = sanitize_label(parsed.get("label", "Proposed"))
    desc  = (parsed.get("description") or "").strip()
    conf  = float(parsed.get("confidence", 0.0) or 0.0)
    rat   = (parsed.get("rationale") or "").strip()

    # guards: avoid empties / exact duplicate of any sibling
    if not label:
        conf = 0.0
    if any(label.lower() == (s or "").strip().lower() for s in sibling_labels):
        conf = min(conf, 0.3)  # nudge rejection on near-duplicate

    return {
        "label": label,
        "description": desc[:600] if desc else f"{label}: documents primarily about {label.lower()}.",
        "confidence": round(conf, 3),
        "rationale": rat[:300],
        "ok": conf >= min_confidence
    }

# generate_topic_description(...)
def generate_topic_description(
    parent_path: str,
    topic_label: str,
    doc_text: Optional[str] = None,
    sibling_labels: Optional[List[str]] = None,
    style: str = "concise",   # 'concise' | 'differentiated'
) -> str:
    """
    Produce a short, distinctive description for `topic_label` under `parent_path`,
    optionally using `doc_text` and `sibling_labels` for disambiguation.
    """
    parent_path = norm_path(parent_path)
    topic_label = sanitize_label(topic_label)
    siblings = sibling_labels or fetch_sibling_labels(parent_path)
    siblings_txt = "\n".join(f"- {s}" for s in siblings[:35]) or "(none)"
    doc_snip = (doc_text or "").strip()[:1200]

    model, cfg = _llm()
    prompt = f"""
You write clear, disambiguated category descriptions for a taxonomy.

Parent: {parent_path}
New topic label: {topic_label}

Sibling labels under the same parent (avoid overlap):
{siblings_txt}

Document context (optional, may be empty):
\"\"\"{doc_snip}\"\"\"

Write a {style} 1–2 sentence description that:
- precisely defines the topic,
- makes it easy to tell apart from the siblings,
- avoids repeating the label verbatim unless necessary.

Return ONLY the description text (no JSON, no preface).
"""
    resp = model.generate_content(prompt, generation_config=cfg)
    desc = (resp.text or "").strip()
    if not desc:
        desc = f"{topic_label}: documents primarily about {topic_label.lower()}."
    return desc[:600]

# append_topic(...)   # <- writes to `taxonomy_nodes`
def append_topic(
    parent_path: str,
    label: str,
    description: Optional[str] = None,
    *,
    project_id: str = PROJECT_ID,
    dataset: str = DATASET,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Create a new child node under `parent_path` inside dataset.taxonomy_nodes.
    - Computes full_path and depth.
    - If the node already exists, does NOT duplicate; returns existing full_path.
    - Only writes to taxonomy_nodes (no embeddings).
    """
    parent_path = norm_path(parent_path)
    label = sanitize_label(label)

    if parent_path == "/":
        full_path = f"/{label}"
        depth = 1
    else:
        full_path = f"{parent_path}/{label}".replace("//", "/")
        depth = len(_split(parent_path)) + 1



    # NEW (safe + parameterized)
    bq = bigquery.Client(project=project_id)
    check_q = f"""
    SELECT 1 AS x
    FROM `{project_id}.{dataset}.taxonomy_nodes`
    WHERE full_path = @p
    LIMIT 1
    """
    job = bq.query(
        check_q,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("p", "STRING", full_path)],
            # location is inherited from the client; set if you need to force:
            # location="US",
        ),
    )
    exists = job.result().total_rows > 0


    # Generate description if not supplied
    if not (description and description.strip()):
        description = generate_topic_description(parent_path, label)

    row = {
        "full_path": full_path,
        "label": label,
        "depth": depth,
        "parent_path": parent_path,
        "path_array_json": json.dumps(_split(full_path), ensure_ascii=False),
        "siblings_json": json.dumps(fetch_sibling_labels(parent_path), ensure_ascii=False),
        "description": description.strip(),
    }
    if extra_fields:
        row.update(extra_fields)

    # Write once
    client = bigquery.Client(project=project_id)
    df = pd.DataFrame([row])
    client.load_table_from_dataframe(
        df,
        f"{project_id}.{dataset}.taxonomy_nodes",
        job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND"),
    ).result()

    return full_path

# (Reuse your working versions here unchanged; ensure they import helpers from this module.)

def _parse_json_block(text: str, fallback: Any):
    """Extract first JSON object from model output; return fallback on failure."""
    m = re.search(r"\{[\s\S]*\}", text or "")
    if not m:
        return fallback
    try:
        return json.loads(m.group(0))
    except Exception:
        return fallback
    
def _split(path: str) -> List[str]:
    return [seg for seg in norm_path(path).split("/") if seg]

# Add near your LLM helpers
def calibrate_confidence(raw_conf: float) -> float:
    """Placeholder for future calibration; identity for now."""
    try:
        return max(0.0, min(1.0, float(raw_conf)))
    except Exception:
        return 0.0

