# src/walk_single.py
from __future__ import annotations
from typing import Dict, Any, Optional, List
import json
from google.cloud import bigquery
from .config import PROJECT_ID, DATASET, VERTEX_LOC, LLM_MODEL, TAXO_TBL
import json, re, pandas as pd
from typing import Dict, List
from google.cloud import bigquery
import datetime as dt


from .config import (
    TAXO_TBL,
    MAX_DEPTH,
    MIN_GAIN,          # keep as a weak backup
    MIN_CONF_GAIN,
    CUM_MIN_CONF_GAIN,
    ABSTAIN_BAR,
    MIN_SIM_BAR,
    MIN_SIM_DELTA,
)
from .bq_utils import fetch_children_minimal
from .creative_llm import (
    categorize_with_llm,
    generate_new_child_with_llm,
    append_topic,
    calibrate_confidence,         # NEW
)
from .embeddings import (
    ensure_doc_embedding,
    ensure_node_context_embedding,
    cosine_sim,
)

DEBUG_WALK = True

def _passes_sim_guardrails(sim_child: float, sim_parent: float) -> bool:
    return (sim_child >= MIN_SIM_BAR) and ((sim_child - sim_parent) >= MIN_SIM_DELTA)

def walk_single_path(
    doc_id: str,
    doc_text: str,
    *,
    taxo_table: str = TAXO_TBL,
    min_conf_gain: float = MIN_CONF_GAIN,
    cum_min_conf_gain: float = CUM_MIN_CONF_GAIN,
    abstain_bar: float = ABSTAIN_BAR,
    max_depth: int = MAX_DEPTH,
    gen_min_conf: float = 0.55,      # generator quality bar (raw, before calibration)
    debug: bool = DEBUG_WALK,
) -> Dict[str, Any]:
    """
    Per level:
      1) Categorize → get picked child with confidence c_child.
         - If c_child < abstain_bar → treat as no pick.
      2) Score sim to child. Check guardrails: sim_bar & sim_delta.
         Compute Δc = c_child - c_parent.
      3) If picked fails bars or Δc < min_conf_gain → try generate child; score similarly.
         - Take generated only if it meets bars AND Δc_gen >= max(min_conf_gain, Δc_picked).
      4) If none viable → stop. Else descend and repeat.
    """
    trace: List[Dict[str, Any]] = []
    curr_path = "/"
    sim_parent = 0.0
    conf_parent = 0.0
    cum_conf_gain = 0.0
    depth = 0

    # Embed doc once
    doc_emb = ensure_doc_embedding(doc_text)
    if debug:
        snip = (doc_text or "").strip().replace("\n", " ")
        print(f"\n[doc {doc_id}] start | snippet={snip[:220]!r}")

    while depth < max_depth:
        children = fetch_children_minimal(curr_path, table=taxo_table)
        if debug:
            print(f"  L{depth} parent={curr_path} | children={len(children)}")

        picked_path: Optional[str] = None
        picked_conf_raw = 0.0
        picked_conf = 0.0
        picked_sim = sim_parent
        picked_dconf = float("-inf")

        # 1) Try categorize among existing children
        if children:
            picks = categorize_with_llm(curr_path, doc_text, children, top_k=1, min_confidence=0.0)
            if debug:
                print(f"    categorize picks: {picks}")
            if picks:
                picked_path = picks[0]["full_path"]
                picked_conf_raw = float(picks[0]["confidence"])
                picked_conf = calibrate_confidence(picked_conf_raw)
                # abstain if low
                if picked_conf < abstain_bar:
                    if debug:
                        print(f"    -> abstain: picked_conf {picked_conf:.3f} < abstain_bar {abstain_bar:.3f}")
                    picked_path = None

        # If we have a picked child, score similarity and Δc
        if picked_path:
            picked_vec = ensure_node_context_embedding(picked_path, table=taxo_table)
            picked_sim = cosine_sim(doc_emb, picked_vec)
            picked_dconf = picked_conf - conf_parent
            if debug:
                print(f"    -> picked {picked_path} | conf(raw)={picked_conf_raw:.3f} conf(cal)={picked_conf:.3f} "
                      f"Δc={picked_dconf:.3f} | sim={picked_sim:.3f} Δsim={(picked_sim - sim_parent):.3f}")

        # 2) Decide if we should try generation
        need_try_generate = False
        if not picked_path:
            need_try_generate = True
        else:
            # picked exists; check bars
            if (picked_dconf < min_conf_gain) or (not _passes_sim_guardrails(picked_sim, sim_parent)):
                need_try_generate = True

        generated_path: Optional[str] = None
        gen_conf_raw = 0.0
        gen_conf = 0.0
        gen_sim = sim_parent
        gen_dconf = float("-inf")

        if need_try_generate:
            sib_labels = [c["label"] for c in children] if children else []
            proposal = generate_new_child_with_llm(curr_path, doc_text, sib_labels, min_confidence=gen_min_conf)
            if debug:
                print(f"    generate proposal: {proposal}")
            if proposal.get("ok"):
                generated_path = append_topic(
                    parent_path=curr_path,
                    label=proposal["label"],
                    description=proposal.get("description", ""),
                )
                gen_conf_raw = float(proposal.get("confidence", 0.0))
                gen_conf = calibrate_confidence(gen_conf_raw)
                gen_vec = ensure_node_context_embedding(generated_path, table=taxo_table)
                gen_sim = cosine_sim(doc_emb, gen_vec)
                gen_dconf = gen_conf - conf_parent
                if debug:
                    print(f"    -> generated {generated_path} | conf(raw)={gen_conf_raw:.3f} conf(cal)={gen_conf:.3f} "
                          f"Δc={gen_dconf:.3f} | sim={gen_sim:.3f} Δsim={(gen_sim - sim_parent):.3f}")

        # 3) Choose candidate that meets bars
        chosen_kind = None
        chosen_path = None
        chosen_conf = conf_parent
        chosen_dconf = float("-inf")
        chosen_sim = sim_parent

        def ok(conf_gain, sim_val):
            return (conf_gain >= min_conf_gain) and _passes_sim_guardrails(sim_val, sim_parent)

        picked_ok = picked_path and ok(picked_dconf, picked_sim)
        gen_ok = generated_path and ok(gen_dconf, gen_sim)

        if picked_ok and gen_ok:
            # prefer higher Δc; ties → higher sim
            if (gen_dconf > picked_dconf) or (gen_dconf == picked_dconf and gen_sim > picked_sim):
                chosen_kind, chosen_path, chosen_conf, chosen_dconf, chosen_sim = \
                    "generated", generated_path, gen_conf, gen_dconf, gen_sim
            else:
                chosen_kind, chosen_path, chosen_conf, chosen_dconf, chosen_sim = \
                    "picked", picked_path, picked_conf, picked_dconf, picked_sim
        elif gen_ok:
            chosen_kind, chosen_path, chosen_conf, chosen_dconf, chosen_sim = \
                "generated", generated_path, gen_conf, gen_dconf, gen_sim
        elif picked_ok:
            chosen_kind, chosen_path, chosen_conf, chosen_dconf, chosen_sim = \
                "picked", picked_path, picked_conf, picked_dconf, picked_sim

        if not chosen_path:
            reason = []
            if picked_path and not picked_ok:
                reason.append(f"picked Δc {picked_dconf:.3f} / sim_ok={_passes_sim_guardrails(picked_sim, sim_parent)}")
            if generated_path and not gen_ok:
                reason.append(f"gen Δc {gen_dconf:.3f} / sim_ok={_passes_sim_guardrails(gen_sim, sim_parent)}")
            if debug:
                print(f"    → stop: no viable child ({'; '.join(reason) or 'none'})")
            break

        # Record hop
        trace.append({
            "level": depth + 1,
            "parent": curr_path,
            "child": chosen_path,
            "kind": chosen_kind,
            "conf_parent": round(conf_parent, 3),
            "conf_child": round(chosen_conf, 3),
            "dconf": round(chosen_dconf, 3),
            "sim": round(chosen_sim, 3),
            "dsim": round(chosen_sim - sim_parent, 3),
        })

        if debug:
            print(f"    -> {chosen_kind} {chosen_path} | conf={chosen_conf:.3f} Δc={chosen_dconf:.3f} "
                  f"| sim={chosen_sim:.3f} Δsim={(chosen_sim - sim_parent):.3f}")

        # Descend
        curr_path = chosen_path
        conf_parent = chosen_conf
        sim_parent = chosen_sim
        cum_conf_gain += chosen_dconf
        depth += 1

    accepted = (cum_conf_gain >= cum_min_conf_gain)
    if debug:
        print("   ✅ accept" if accepted else "   ❌ reject",
              f"(final_conf={conf_parent:.3f} cum_Δc={cum_conf_gain:.3f} sim={sim_parent:.3f})")

    result = {
        "doc_id": doc_id,
        "final_tag": curr_path if accepted else None,
        "final_sim": round(sim_parent, 4),
        "final_conf": round(conf_parent, 4),
        "cum_conf_gain": round(cum_conf_gain, 4),
        "trace": trace,
        "accepted": accepted,
    }

    # (optional) write to BQ if you already added write_result_to_bq
    try:
        write_result_to_bq({
            "doc_id": result["doc_id"],
            "final_tag": result["final_tag"],
            "final_sim": result["final_sim"],
            "cum_gain": result["cum_conf_gain"],  # store confidence gain here or add a new column
            "trace": result["trace"],
            "accepted": result["accepted"],
        })
    except Exception as e:
        if debug:
            print(f"[warn] failed to write doc {doc_id} to BigQuery: {e}")

    return result


def write_result_to_bq(
    res: dict,
    *,
    project_id: str = PROJECT_ID,
    dataset: str = DATASET,
    table: str = "doc_tags_adaptive",
    disposition: str = "WRITE_APPEND",   # change to "WRITE_TRUNCATE" to replace
):
    """
    Writes the result of walk_single_path as one row to BigQuery:
      columns: id, final_tag, final_sim, cum_gain, accepted, trace_json
    """
    table_fqn = f"{project_id}.{dataset}.{table}"
    row = {
        "id": res.get("doc_id"),
        "final_tag": res.get("final_tag"),
        "final_sim": float(res.get("final_sim", 0.0)),
        "cum_gain": float(res.get("cum_gain", 0.0)),
        "accepted": bool(res.get("accepted", False)),
        "trace_json": json.dumps(res.get("trace", []), ensure_ascii=False),
    }
    df = pd.DataFrame([row])
    client = bigquery.Client(project=project_id)
    job = client.load_table_from_dataframe(
        df,
        table_fqn,
        job_config=bigquery.LoadJobConfig(write_disposition=disposition),
    )
    job.result()

# Normalized writer: (doc_id, tag_full_path, tag_label, tag_depth, top_level, is_leaf)
def write_result_to_bq_normalized(
    res: dict,
    *,
    project_id: str,
    dataset: str,
    table: str = "doc_tags_adaptive_2",
    include_ancestors: bool = True,
):
    """
    Writes normalized tag rows for a single walk result:
      - One row per (doc, tag)
      - Always includes the leaf if accepted
      - Optionally includes all ancestors up to the leaf (recommended)
    """
    from google.cloud import bigquery
    import pandas as pd
    import datetime as dt

    def _split_path(p: str):
        p = (p or "").strip("/")
        return [s for s in p.split("/") if s]

    if not res.get("accepted") or not res.get("final_tag"):
        return  # nothing to write

    doc_id = str(res.get("doc_id"))
    leaf = res["final_tag"]
    parts = _split_path(leaf)

    # Build path chain: /A, /A/B, /A/B/C ...
    paths = []
    curr = ""
    for seg in parts:
        curr = f"{curr}/{seg}" if curr else f"/{seg}"
        paths.append(curr)

    if not include_ancestors:
        paths = [leaf]

    rows = []
    now = dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    for p in paths:
        segs = _split_path(p)
        rows.append({
            "id": doc_id,
            "tag_full_path": p,
            "tag_label": segs[-1] if segs else "",
            "tag_depth": len(segs),
            "top_level": segs[0] if segs else "",
            "is_leaf": (p == leaf),
        })

    df = pd.DataFrame(rows)
    # enforce dtypes to avoid pyarrow surprises
    df["id"] = df["id"].astype(str)
    df["tag_full_path"] = df["tag_full_path"].astype(str)
    df["tag_label"] = df["tag_label"].astype(str)
    df["tag_depth"] = df["tag_depth"].astype("int64")
    df["top_level"] = df["top_level"].astype(str)
    df["is_leaf"] = df["is_leaf"].astype(bool)

    client = bigquery.Client(project=project_id)
    table_fqn = f"{project_id}.{dataset}.{table}"
    job = client.load_table_from_dataframe(
        df,
        table_fqn,
        job_config=bigquery.LoadJobConfig(
            write_disposition="WRITE_APPEND",
            schema=[
                bigquery.SchemaField("id", "STRING"),
                bigquery.SchemaField("tag_full_path", "STRING"),
                bigquery.SchemaField("tag_label", "STRING"),
                bigquery.SchemaField("tag_depth", "INT64"),
                bigquery.SchemaField("top_level", "STRING"),
                bigquery.SchemaField("is_leaf", "BOOL"),
            ],
        ),
    )
    job.result()



def print_trace_simple(res: dict, show_final_desc: bool = False):
    print(f"\n=== Trace for doc {res['doc_id']} ===")

    for step in res["trace"]:
        print("DEBUG step:", step)  # 👈 shows raw dict
        if not isinstance(step, dict):
            continue
        print(
            f"  L{step.get('depth', '?')} "
            f"{step.get('parent', '?')} → {step.get('chosen', '?')} "
            f"sim={step.get('sim', 0):.3f} gain={step.get('gain', 0):.3f} (chosen)"
        )
        if show_final_desc and "node_desc" in step:
            print(f"    └─ node_desc: {step['node_desc'][:300]}...")

    if res.get("accepted"):
        print(
            f"✅ Final tag: {res.get('final_tag')} "
            f"(sim={res.get('final_sim', 0):.3f}, cum_gain={res.get('cum_gain', 0):.3f})"
        )
    else:
        print("❌ No suitable tag found.")

def _split_path(p: str) -> List[str]:
    p = (p or "").strip("/")
    return [s for s in p.split("/") if s]

def _top_level(p: str) -> str:
    parts = _split_path(p)
    return parts[0] if parts else ""

def explode_tags_for_result(res: dict, include_ancestors: bool = True) -> List[Dict]:
    """
    Turn a walk_single result into a list of normalized tag rows.
    Strategy:
      - Always include the leaf if accepted.
      - Optionally include all ancestors of that leaf (gives you 2–4 tags quickly).
    """
    out: List[Dict] = []
    doc_id = str(res.get("doc_id"))
    leaf = res.get("final_tag")

    if not res.get("accepted") or not leaf:
        return out

    paths = []
    if include_ancestors:
        parts = _split_path(leaf)
        # build root-to-leaf chain: /A, /A/B, /A/B/C ...
        curr = ""
        for seg in parts:
            curr = f"{curr}/{seg}" if curr else f"/{seg}"
            paths.append(curr)
    else:
        paths = [leaf]

    for p in paths:
        segs = _split_path(p)
        row = {
            "id": doc_id,
            "tag_full_path": p,
            "tag_label": segs[-1] if segs else "",
            "tag_depth": len(segs),
            "top_level": segs[0] if segs else "",
            "is_leaf": (p == leaf),
        }
        out.append(row)
    return out



def write_doc_tags_normalized(rows: list[dict],
                              project_id: str = PROJECT_ID,
                              dataset: str = DATASET,
                              table: str = "doc_tags_adaptive_2"):
    if not rows:
        return

    df = pd.DataFrame(rows)


    # Enforce schema-friendly types
    df["id"] = df["id"].astype(str)
    df["tag_full_path"] = df["tag_full_path"].astype(str)
    df["tag_label"] = df["tag_label"].astype(str)
    df["tag_depth"] = df["tag_depth"].astype("int64")
    df["top_level"] = df["top_level"].astype(str)
    df["is_leaf"] = df["is_leaf"].astype(bool)

    client = bigquery.Client(project=project_id)
    table_fqn = f"{project_id}.{dataset}.{table}"

    job = client.load_table_from_dataframe(
        df,
        table_fqn,
        job_config=bigquery.LoadJobConfig(
            write_disposition="WRITE_APPEND",
            schema=[
                bigquery.SchemaField("id", "STRING"),
                bigquery.SchemaField("tag_full_path", "STRING"),
                bigquery.SchemaField("tag_label", "STRING"),
                bigquery.SchemaField("tag_depth", "INT64"),
                bigquery.SchemaField("top_level", "STRING"),
                bigquery.SchemaField("is_leaf", "BOOL"),
            ],
        ),
    )
    job.result()


