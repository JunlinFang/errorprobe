"""Multi-(model, subset) sweep driver for standalone ErrorProbe + VEM."""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

from .common import nogt_root
from .program import PAPER_DEFAULTS

_LOCAL_KNOBS = {
    "dtype": "bfloat16",
    "seed": 0,
    "temperature": 0.7,
    "top_p": 1.0,
    "gen_max_tokens": 2048,
    "enable_thinking": False,
    "gpu_memory_utilization": 0.90,
    "tensor_parallel_size": 1,
    "max_model_len": None,
    "truncate_prompt_tokens": None,
}


def load_cfg(path: Path, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for ov in overrides:
        key, _, val = ov.partition("=")
        parts, node = key.split("."), cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def _knob(spec: dict, cfg: dict, key: str):
    return spec.get(key, cfg.get(key, _LOCAL_KNOBS[key]))


def model_args(model: str, spec: dict, cfg: dict) -> list[str]:
    backend = spec.get("backend", "openai")
    if backend == "openai":
        argv = ["--backend", "openai", "--model", spec.get("model", model)]
        if spec.get("base_url"):
            argv += ["--api-base-url", str(spec["base_url"])]
        if spec.get("api_key_env"):
            argv += ["--api-key-env", str(spec["api_key_env"])]
        if spec.get("concurrency") is not None:
            argv += ["--api-concurrency", str(spec["concurrency"])]
        if spec.get("max_retries") is not None:
            argv += ["--api-max-retries", str(spec["max_retries"])]
        for k, v in (spec.get("headers") or {}).items():
            argv += ["--api-header", f"{k}={v}"]
        for k, v in (spec.get("params") or {}).items():
            argv += ["--api-param", f"{k}={v}"]
        return argv
    if backend in ("hf", "vllm"):
        argv = [
            "--backend", backend,
            "--model", str(spec["model_path"]),
            *(["--tokenizer", str(spec["tokenizer"])] if spec.get("tokenizer") else []),
            "--dtype", str(_knob(spec, cfg, "dtype")),
            "--seed", str(_knob(spec, cfg, "seed")),
            "--temperature", str(_knob(spec, cfg, "temperature")),
            "--top_p", str(_knob(spec, cfg, "top_p")),
            "--gen_max_tokens", str(_knob(spec, cfg, "gen_max_tokens")),
            "--enable_thinking", str(_knob(spec, cfg, "enable_thinking")),
            "--gpu_memory_utilization", str(_knob(spec, cfg, "gpu_memory_utilization")),
            "--tensor_parallel_size", str(_knob(spec, cfg, "tensor_parallel_size")),
        ]
        for key in ("max_model_len", "truncate_prompt_tokens"):
            val = _knob(spec, cfg, key)
            if val is not None:
                argv += [f"--{key}", str(val)]
        return argv
    if backend == "dummy":
        return ["--backend", "dummy", "--model", "dummy"]
    raise SystemExit(f"Unsupported backend {backend!r} for model {model!r}")


def paper_args(spec: dict, cfg: dict) -> list[str]:
    merged = {**(cfg.get("paper") or {}), **(spec.get("paper") or {})}
    argv: list[str] = []
    for key, val in merged.items():
        if key in PAPER_DEFAULTS:
            argv += [f"--{key.replace('_', '-')}", str(val)]
        elif key in _LOCAL_KNOBS and spec.get("backend") in ("hf", "vllm"):
            argv += [f"--{key}", str(val)]
    return argv


def main() -> None:
    p = argparse.ArgumentParser(prog="errorprobe.sweep")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--gt", default=None, choices=["with", "without"])
    p.add_argument("--memory", default=None, choices=["stream", "off"])
    p.add_argument("--reuse-round1-root", default=None,
                   help="Optional root containing <subset>/<model>/errorprobe_paper/ to reuse Round 1.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cfg = load_cfg(args.config, args.overrides)
    specs = cfg.get("model_specs", {})
    gt = args.gt or cfg.get("gt", "without")
    memory_mode = args.memory or cfg.get("memory", "stream")
    outputs_root = cfg["outputs_root"] if gt == "with" else nogt_root(cfg["outputs_root"])

    vem = cfg.get("vem") or {}
    for model in cfg["models"]:
        if model not in specs:
            raise SystemExit(f"No model_specs entry for {model!r}")
        spec = specs[model]
        for subset in cfg["subsets"]:
            argv = [
                *model_args(model, spec, cfg),
                "--model-name", model,
                "--input", f"{cfg['data_dir']}/{subset}",
                "--output", f"{outputs_root}/{subset}/{model}",
                "--gt", gt,
                "--memory", memory_mode,
                *paper_args(spec, cfg),
            ]
            if vem.get("tau") is not None:
                argv += ["--vem-tau", str(vem["tau"])]
            if vem.get("tau_ret") is not None:
                argv += ["--vem-tau-ret", str(vem["tau_ret"])]
            if vem.get("top_k") is not None:
                argv += ["--vem-top-k", str(vem["top_k"])]
            if vem.get("alpha") is not None:
                argv += ["--vem-alpha", str(vem["alpha"])]
            if cfg.get("method_dir"):
                argv += ["--method-dir", str(cfg["method_dir"])]
            if args.reuse_round1_root:
                r1_dir = Path(args.reuse_round1_root) / subset / model / "errorprobe_paper"
                if r1_dir.exists():
                    argv += ["--reuse-round1", str(r1_dir)]
            if cfg.get("start_idx") is not None:
                argv += ["--start_idx", str(cfg["start_idx"])]
            if cfg.get("end_idx") is not None:
                argv += ["--end_idx", str(cfg["end_idx"])]
            if cfg.get("overwrite"):
                argv += ["--overwrite"]

            cmd = [sys.executable, "-m", "errorprobe.predict", *argv]
            print(" ".join(shlex.quote(c) for c in cmd), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
