# src/utils_paths.py
from __future__ import annotations
import re
from typing import List, Iterable

def norm_path(p: str) -> str:
    p = (p or "").strip()
    if not p: return "/"
    if not p.startswith("/"): p = "/" + p
    p = re.sub(r"/+", "/", p).rstrip("/")
    return p if p else "/"

def split_path(path: str) -> List[str]:
    return [seg for seg in norm_path(path).split("/") if seg]

def path_prefixes(path: str) -> Iterable[str]:
    parts = split_path(path)
    for i in range(1, len(parts)+1):
        yield "/" + "/".join(parts[:i])

def escape_sql(s: str) -> str:
    return (s or "").replace("'", "''")

def sanitize_label(label: str) -> str:
    s = (label or "").strip().replace("/", " / ")
    s = re.sub(r"\s+", " ", s)
    return s[:80]
