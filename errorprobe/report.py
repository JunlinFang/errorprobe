"""Evaluation script reproducing SOAP Table 1 / Table 13 exact splits + full-dataset accuracy.

Usage:
    python -m errorprobe.report --data-dir data/ww --pred-root outputs-nogt/ww
    python -m errorprobe.report --data-dir data/traceelephant --pred-root outputs-nogt/traceelephant
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import _get_sorted_json_files, split_data, standardize_role

# Exact Table 1 / Table 13 3-seed test windows from SOAP (configs/main_text.yaml)
CE_SUBSETS = ("arc", "gaia", "hotpot", "math500", "mmlu_pro", "musique", "wikimqa")
TABLE1_SEEDS: dict[str, list[int]] = {
    "algorithm-generated": [3, 4, 5],
    "hand-crafted": [13, 14, 15],
    "captain": [22, 23, 24],
    "magentic": [15, 16, 17],
    **{s: [17, 18, 19] for s in CE_SUBSETS},
}


def _norm_agent(x) -> str | None:
    if x is None:
        return None
    return standardize_role(str(x)).strip().lower()


def _agent_hit(pred, gold) -> bool:
    p, g = _norm_agent(pred), _norm_agent(gold)
    if p is None or g is None or g == "":
        return False
    return p == g or g in p


def _step_hit(pred, gold) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return int(pred) == int(gold)
    except (TypeError, ValueError):
        return False


def _acc(ids: list[str], preds: dict[str, dict]) -> tuple[float, float]:
    if not ids:
        return 0.0, 0.0
    ac = sc = 0
    for i in ids:
        row = preds.get(str(i))
        if row is None:
            continue
        ac += _agent_hit(row.get("predicted_agent"), row.get("gold_agent"))
        sc += _step_hit(row.get("predicted_step"), row.get("gold_step"))
    return 100.0 * ac / len(ids), 100.0 * sc / len(ids)


def load_predictions(method_dir: Path) -> dict[str, dict]:
    preds: dict[str, dict] = {}
    for path in method_dir.glob("*.json"):
        if not path.stem.isdigit():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        preds[str(doc["id"])] = doc
    return preds


def eval_dir(data_subset_dir: Path, method_dir: Path, subset: str) -> dict:
    files = _get_sorted_json_files(data_subset_dir)
    all_ids = [Path(f).stem for f in files]
    preds = load_predictions(method_dir)

    full_agent, full_step = _acc(all_ids, preds)
    seeds = TABLE1_SEEDS.get(subset, [1, 2, 3])
    seed_steps, seed_agents = [], []
    for s in seeds:
        _trval, test = split_data(files, 0.5, s)
        test_ids = [Path(f).stem for f in test]
        a, st = _acc(test_ids, preds)
        seed_agents.append(a)
        seed_steps.append(st)

    n_ret = sum(1 for d in preds.values() if d.get("retrieved_patterns"))
    n_com = sum(1 for d in preds.values() if d.get("memory_committed"))
    n_null = sum(1 for d in preds.values() if d.get("predicted_step") is None)
    return {
        "n_corpus": len(all_ids),
        "n_done": len(preds),
        "n_null": n_null,
        "n_retrieved": n_ret,
        "n_committed": n_com,
        "seeds": seeds,
        "step_test_mean": float(np.mean(seed_steps)),
        "step_test_std": float(np.std(seed_steps)),
        "agent_test_mean": float(np.mean(seed_agents)),
        "agent_test_std": float(np.std(seed_agents)),
        "step_full": full_step,
        "agent_full": full_agent,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate ErrorProbe (+ VEM) predictions.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--pred-root", type=Path, required=True)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    rows = []
    header = (
        f"{'subset':20s} {'model':14s} {'method':18s} {'done':9s} "
        f"{'step@1(T1-3s)':15s} {'agent@1(T1-3s)':15s} {'step@1(full)':12s} {'ret/com':9s}"
    )
    print(header)
    print("-" * len(header))

    for subset_dir in sorted(args.pred_root.iterdir()):
        if not subset_dir.is_dir() or subset_dir.name == "reports":
            continue
        subset = subset_dir.name
        corpus_dir = args.data_dir / subset
        if not corpus_dir.is_dir():
            continue
        for model_dir in sorted(subset_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            for method_dir in sorted(model_dir.iterdir()):
                if not method_dir.is_dir():
                    continue
                res = eval_dir(corpus_dir, method_dir, subset)
                row = {"subset": subset, "model": model_dir.name, "method": method_dir.name, **res}
                rows.append(row)
                print(
                    f"{subset:20s} {model_dir.name:14s} {method_dir.name:18s} "
                    f"{res['n_done']:3d}/{res['n_corpus']:<5d} "
                    f"{res['step_test_mean']:6.2f} +/- {res['step_test_std']:4.2f} "
                    f"{res['agent_test_mean']:6.2f} +/- {res['agent_test_std']:4.2f} "
                    f"{res['step_full']:10.2f}%  "
                    f"{res['n_retrieved']:3d}/{res['n_committed']:<4d}"
                )

    # Print Correct-Error unweighted macro-average across the 7 pools (matching Appendix A.1)
    by_mm: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if r["subset"] in CE_SUBSETS:
            by_mm.setdefault((r["model"], r["method"]), []).append(r)
    for (model, method), grp in sorted(by_mm.items()):
        if len(grp) == len(CE_SUBSETS):
            # Per-seed macro mean across the 7 subsets, then mean +/- std across the 3 seeds
            seeds = TABLE1_SEEDS[CE_SUBSETS[0]]
            seed_step_means, seed_agent_means = [], []
            for s in seeds:
                st_vals, ag_vals = [], []
                for sub in CE_SUBSETS:
                    files = _get_sorted_json_files(args.data_dir / sub)
                    preds = load_predictions(args.pred_root / sub / model / method)
                    _trval, test = split_data(files, 0.5, s)
                    a, st = _acc([Path(f).stem for f in test], preds)
                    ag_vals.append(a)
                    st_vals.append(st)
                seed_step_means.append(float(np.mean(st_vals)))
                seed_agent_means.append(float(np.mean(ag_vals)))
            full_step = float(np.mean([g["step_full"] for g in grp]))
            tot_done = sum(g["n_done"] for g in grp)
            tot_corp = sum(g["n_corpus"] for g in grp)
            tot_ret = sum(g["n_retrieved"] for g in grp)
            tot_com = sum(g["n_committed"] for g in grp)
            print("-" * len(header))
            print(
                f"{'CE (macro-avg 7)':20s} {model:14s} {method:18s} "
                f"{tot_done:4d}/{tot_corp:<4d} "
                f"{np.mean(seed_step_means):6.2f} +/- {np.std(seed_step_means):4.2f} "
                f"{np.mean(seed_agent_means):6.2f} +/- {np.std(seed_agent_means):4.2f} "
                f"{full_step:10.2f}%  "
                f"{tot_ret:3d}/{tot_com:<4d}"
            )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
