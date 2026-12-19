"""Shared utilities: corpus loading, split reproduction, and text normalization.

``split_data``, ``_get_sorted_json_files``, ``standardize_role``, and
``strip_think`` are preserved verbatim from the SOAP / attrib-prompting
evaluation codebase so per-seed test splits and metrics match Table 1 & Table 13
exactly.
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_DANGLING_CLOSE = re.compile(r"^.*?</think>", re.DOTALL)


def strip_think(text: str | None) -> str:
    """Remove reasoning traces so JSON parsers see only the final answer."""
    if text is None:
        return ""
    out = _THINK_BLOCK.sub("", text)
    if "</think>" in out:
        out = _DANGLING_CLOSE.sub("", out)
    return out.strip()


def strip_names(record: dict) -> dict:
    """Drop turn ``name`` keys so role-based agent extraction is uniform."""
    return {
        **record,
        "history": [{k: v for k, v in t.items() if k != "name"} for t in record["history"]],
    }


def _get_sorted_json_files(directory_path: str | Path) -> list[str]:
    try:
        files = [f for f in os.listdir(directory_path) if f.endswith(".json")]
        return sorted(files, key=lambda x: int("".join(filter(str.isdigit, x)) or 0))
    except FileNotFoundError:
        print(f"Error: Directory not found at {directory_path}")
        return []
    except Exception as e:
        print(f"Error reading or sorting files in {directory_path}: {e}")
        return []


def _load_json_data(file_path: str | Path) -> dict | None:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {file_path}")
        return None
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None


def load_records(directory: str | Path) -> list[dict]:
    """Load raw trajectory JSONs into ErrorProbe-ready records."""
    records = []
    for fn in _get_sorted_json_files(directory):
        data = _load_json_data(Path(directory) / fn)
        if not data:
            continue
        history = data.get("history", [])
        if not history:
            continue
        records.append({
            "id": Path(fn).stem,
            "filename": fn,
            "question_id": data.get("question_ID") or data.get("question_id"),
            "history": history,
            "question": data.get("question", ""),
            "ground_truth": data.get("ground_truth", ""),
            "gold_agent": data.get("mistake_agent"),
            "gold_step": data.get("mistake_step"),
            "system_prompt": data.get("system_prompt"),
        })
    return records


def split_data(data: list, ratio: float, seed: int) -> tuple[list, list]:
    """Shuffle a copy under ``seed``, cut at ``int(len*ratio)``."""
    data = data.copy()
    random.seed(seed)
    random.shuffle(data)
    i = int(len(data) * ratio)
    return data[:i], data[i:]


def standardize_role(role: str) -> str:
    if "orchestrator" in role.lower():
        return "Orchestrator"
    return role


def nogt_root(path: str) -> str:
    path = str(path)
    head, sep, rest = path.partition("/")
    if head == "outputs":
        return "outputs-nogt" + sep + rest
    if head.startswith("outputs-") and head.endswith("-gt"):
        return head[: -len("-gt")] + "-nogt" + sep + rest
    raise ValueError(f"cannot derive without-GT root for {path!r}")
