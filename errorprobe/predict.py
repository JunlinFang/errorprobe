"""CLI runner for ErrorProbe with Verified Episodic Memory (VEM).

Supports:
  - OpenAI API models: gpt-4o, gpt-5, gpt-5.1, or any OpenAI-compatible endpoint
  - Local open-weight models: Qwen3.5-9B, DeepSeek-R1-Distill-Llama-8B (via ``hf`` or ``vllm``)
  - Keyless deterministic smoke testing (``--backend dummy``)
  - Memory modes: ``stream`` (Algorithm 1 online VEM, default) or ``off`` (memory disabled)
  - Optional ``--reuse-round1 <dir>`` to reuse cached Round-1 tags/graph from an
    existing ``errorprobe_paper`` output directory (exact same Round 1, faster Rounds 2-4)
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .backends import get_backend
from .common import load_records
from .memory import VEMConfig, VerifiedEpisodicMemory
from .program import METHOD_PAPER, METHOD_VEM, PAPER_DEFAULTS, errorprobe_vem_program
from .runner import OutputWriter, run_batched, run_sequential, run_streaming


def _bool(x: str) -> bool:
    return str(x).strip().lower() in {"1", "true", "yes", "y", "t"}


def _parse_kv(pairs: list[str], flag: str, *, coerce_yaml: bool = False) -> dict:
    out: dict = {}
    for pair in pairs:
        key, sep, val = pair.partition("=")
        if not sep:
            raise SystemExit(f"{flag} expects KEY=VALUE, got {pair!r}")
        out[key.strip()] = yaml.safe_load(val) if coerce_yaml else val
    return out


def build_backend(args: argparse.Namespace):
    if args.backend == "dummy":
        return get_backend("dummy")
    if args.backend == "openai":
        return get_backend(
            "openai",
            model=args.model,
            base_url=args.api_base_url,
            api_key_env=args.api_key_env,
            headers=_parse_kv(args.api_header, "--api-header"),
            params=_parse_kv(args.api_param, "--api-param", coerce_yaml=True),
            concurrency=args.api_concurrency,
            max_retries=args.api_max_retries,
        )
    return get_backend(
        args.backend,
        model_path=args.model,
        tokenizer=args.tokenizer,
        dtype=args.dtype,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_gen_tokens=args.gen_max_tokens,
        enable_thinking=args.enable_thinking,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        truncate_prompt_tokens=args.truncate_prompt_tokens,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ErrorProbe + Verified Episodic Memory.")
    p.add_argument("--model", required=True, help="API model name or local checkpoint path.")
    p.add_argument("--model-name", default=None, help="Short label for output metadata.")
    p.add_argument("--input", required=True, help="Directory of trajectory JSON files.")
    p.add_argument("--output", required=True, help="Model-level output directory.")
    p.add_argument("--method-dir", default=None, help="Subdirectory override under --output.")
    p.add_argument("--backend", default="openai", choices=["openai", "hf", "vllm", "dummy"])
    p.add_argument("--gt", default="without", choices=["with", "without"])

    # Paper pipeline knobs
    p.add_argument("--max-hypotheses", type=int, default=PAPER_DEFAULTS["max_hypotheses"])
    p.add_argument("--chunk-chars", type=int, default=PAPER_DEFAULTS["chunk_chars"])
    p.add_argument("--condensed-chars", type=int, default=PAPER_DEFAULTS["condensed_chars"])
    p.add_argument("--include-mast-examples", type=_bool, default=PAPER_DEFAULTS["include_mast_examples"])
    p.add_argument("--sequential-edges", default=PAPER_DEFAULTS["sequential_edges"], choices=["fallback", "always"])

    # Verified Episodic Memory (VEM) knobs (Paper Sec. 4.4 & Table 3)
    p.add_argument("--memory", default="stream", choices=["stream", "off"],
                   help="'stream' runs Algorithm 1 with Verified Episodic Memory; 'off' disables memory.")
    p.add_argument("--vem-tau", type=float, default=0.70, help="VBW confidence threshold tau (Table 3).")
    p.add_argument("--vem-tau-ret", type=float, default=0.75, help="Strict retrieval similarity threshold (Sec. 4.4).")
    p.add_argument("--vem-top-k", type=int, default=5, help="Max retrieved memory patterns k (Table 3).")
    p.add_argument("--vem-alpha", type=float, default=0.60, help="Hybrid weight alpha (Table 3).")
    p.add_argument("--vem-max-entries", type=int, default=200, help="Maximum memory bank size.")
    p.add_argument("--memory-init", default=None, help="Optional saved memory JSON to warm-start from.")
    p.add_argument("--reuse-round1", default=None,
                   help="Optional existing errorprobe_paper dir to reuse cached Round-1 tags & graph.")
    p.add_argument("--reuse-when-empty", action="store_true",
                   help="When --reuse-round1 is set and 0 patterns are retrieved, reuse cached Rounds 2-4 too.")

    # Local model knobs (hf / vllm)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16", "auto"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--gen_max_tokens", type=int, default=2048)
    p.add_argument("--enable_thinking", type=_bool, default=False)
    p.add_argument("--max_model_len", type=int, default=None)
    p.add_argument("--truncate_prompt_tokens", type=int, default=None)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    p.add_argument("--tensor_parallel_size", type=int, default=1)

    # API knobs (openai)
    p.add_argument("--api-base-url", default=None)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--api-header", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--api-concurrency", type=int, default=8)
    p.add_argument("--api-max-retries", type=int, default=6)
    p.add_argument("--api-param", action="append", default=[], metavar="KEY=VALUE")

    # Slice & resume
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--end_idx", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def _load_round1_cache(cache_dir: str | None, traj_id: str) -> dict | None:
    if not cache_dir:
        return None
    p = Path(cache_dir) / f"{traj_id}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> None:
    args = parse_args()
    model_name = args.model_name or args.model
    use_mem = args.memory == "stream"
    method = METHOD_VEM if use_mem else METHOD_PAPER
    method_dir = args.method_dir or method
    include_gt = args.gt == "with"

    writer = OutputWriter(Path(args.output) / method_dir, overwrite=args.overwrite)
    done = writer.done_ids()

    records = load_records(args.input)
    end_idx = args.end_idx if args.end_idx is not None else len(records)
    records = records[args.start_idx:end_idx]
    remaining = [r for r in records if r["id"] not in done]

    print(
        f"  {len(records)} trajectories [{args.start_idx}:{end_idx}] from {args.input}"
        f" -- {len(done)} done, {len(remaining)} to run (memory={args.memory})",
        flush=True,
    )
    if not remaining:
        print(f"  skip (complete): {writer.dir}")
        return

    # Initialize or resume Verified Episodic Memory state
    memory: VerifiedEpisodicMemory | None = None
    mem_state_path = writer.dir / "_memory.json"
    if use_mem:
        vem_cfg = VEMConfig(
            top_k=args.vem_top_k,
            tau=args.vem_tau,
            tau_ret=args.vem_tau_ret,
            alpha=args.vem_alpha,
            max_entries=args.vem_max_entries,
        )
        if not args.overwrite and mem_state_path.exists():
            memory = VerifiedEpisodicMemory.load(mem_state_path, config_override=vem_cfg)
            print(f"  resumed VEM memory bank: {len(memory)} entries from {mem_state_path}")
        elif args.memory_init:
            memory = VerifiedEpisodicMemory.load(args.memory_init, config_override=vem_cfg)
            print(f"  warm-started VEM memory bank: {len(memory)} entries from {args.memory_init}")
        else:
            memory = VerifiedEpisodicMemory(vem_cfg)

    backend = build_backend(args)
    writer.write_run_config({
        "model": model_name,
        "model_arg": args.model,
        "method": method,
        "method_dir": method_dir,
        "memory_mode": args.memory,
        "vem_config": {
            "tau": args.vem_tau,
            "tau_ret": args.vem_tau_ret,
            "top_k": args.vem_top_k,
            "alpha": args.vem_alpha,
            "max_entries": args.vem_max_entries,
        } if use_mem else None,
        "reuse_round1": args.reuse_round1,
        "subset": Path(args.input).name,
        "backend": args.backend,
        "request_params": backend.request_params,
        "gt_in_prompt": include_gt,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_total": len(records),
        "n_already_done": len(done),
        "n_remaining": len(remaining),
        "resumed": bool(done),
        "paper_params": {
            "max_hypotheses": args.max_hypotheses,
            "chunk_chars": args.chunk_chars,
            "condensed_chars": args.condensed_chars,
            "include_mast_examples": args.include_mast_examples,
            "sequential_edges": args.sequential_edges,
        },
    })

    def on_done(record: dict, pred: dict) -> None:
        writer.write(record["id"], {
            "id": record["id"],
            "filename": record["filename"],
            "question_id": record["question_id"],
            "method": method,
            "memory_mode": args.memory,
            "model": model_name,
            "backend": args.backend,
            "gt_in_prompt": include_gt,
            "predicted_agent": pred["predicted_agent"],
            "predicted_step": pred["predicted_step"],
            "gold_agent": record["gold_agent"],
            "gold_step": record["gold_step"],
            "raw": pred["raw"],
            "calls": pred["calls"],
            **{
                k: v
                for k, v in pred.items()
                if k not in ("predicted_agent", "predicted_step", "raw", "calls")
            },
        })
        if memory is not None:
            memory.save(mem_state_path)

    def make_program(rec: dict):
        return errorprobe_vem_program(
            rec,
            include_gt=include_gt,
            max_hypotheses=args.max_hypotheses,
            chunk_chars=args.chunk_chars,
            condensed_chars=args.condensed_chars,
            include_mast_examples=args.include_mast_examples,
            sequential_edges_mode=args.sequential_edges,
            memory=memory,
            update_memory=use_mem,
            cached_round1=_load_round1_cache(args.reuse_round1, rec["id"]),
            reuse_when_empty=args.reuse_when_empty,
            memory_tau=args.vem_tau,
        )

    t0 = time.perf_counter()
    if use_mem:
        run_sequential(remaining, make_program, backend, on_done)
    elif backend.prefers_streaming:
        programs = [(r, make_program(r)) for r in remaining]
        run_streaming(programs, backend, on_done, max_workers=args.api_concurrency)
    else:
        programs = [(r, make_program(r)) for r in remaining]
        run_batched(programs, backend, on_done)
    elapsed = time.perf_counter() - t0

    n_written = len(writer.done_ids())
    mem_msg = f", VEM entries={len(memory)}" if memory is not None else ""
    print(f"  wrote {writer.dir} ({n_written}/{len(records)} files, {elapsed:.1f}s{mem_msg})", flush=True)


if __name__ == "__main__":
    main()
