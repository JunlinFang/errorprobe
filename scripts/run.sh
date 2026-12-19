#!/usr/bin/env bash
# Front door for standalone ErrorProbe + Verified Episodic Memory (VEM).
#
# Examples (API):
#   export OPENAI_API_KEY=sk-...
#   DATASET=ww MODEL=gpt-4o bash scripts/run.sh
#   DATASET=ww MODEL=gpt-5.1 bash scripts/run.sh
#   DATASET=traceelephant MODEL=gpt-4o bash scripts/run.sh
#
# Examples (Local GPU):
#   DATASET=ww MODEL=qwen3.5-9b GPU=0 bash scripts/run.sh
#   DATASET=ww MODEL=deepseek-8b GPU=0 bash scripts/run.sh
#
# Spot-check first N samples:
#   DATASET=ww SUBSET=algorithm-generated MODEL=gpt-4o END_IDX=3 bash scripts/run.sh
set -euo pipefail

usage() {
  echo "Usage: DATASET=<ww|traceelephant|correct-error> MODEL=<gpt-4o|gpt-5|gpt-5.1|qwen3.5-9b|deepseek-8b> [SUBSET=...] bash scripts/run.sh" >&2
  echo "Optional env: MEMORY=stream|off (default: stream), GT=without|with (default: without)," >&2
  echo "  START_IDX, END_IDX, OVERWRITE=1, DRY_RUN=1, GPU=<idx>, REUSE_ROUND1_ROOT=<dir>, PYTHON=<bin>" >&2
  exit 1
}
[[ -n "${DATASET:-}" ]] || usage

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-}"
CONFIG="${CONFIG:-}"

if [[ -z "$CONFIG" ]]; then
  if [[ "$MODEL" == "qwen3.5-9b" || "$MODEL" == "deepseek-8b" ]]; then
    CONFIG="configs/${DATASET}-local.yaml"
  else
    CONFIG="configs/${DATASET}-api.yaml"
  fi
fi
[[ -f "$CONFIG" ]] || { echo "error: config not found: $CONFIG" >&2; exit 1; }

ARGS=(--config "$CONFIG")
[[ -n "$MODEL" ]]              && ARGS+=(--set "models=[${MODEL}]")
[[ -n "${SUBSET:-}" ]]         && ARGS+=(--set "subsets=[${SUBSET}]")
[[ -n "${GT:-}" ]]             && ARGS+=(--gt "${GT}")
[[ -n "${MEMORY:-}" ]]         && ARGS+=(--memory "${MEMORY}")
[[ -n "${REUSE_ROUND1_ROOT:-}" ]] && ARGS+=(--reuse-round1-root "${REUSE_ROUND1_ROOT}")
[[ -n "${START_IDX:-}" ]]      && ARGS+=(--set "start_idx=${START_IDX}")
[[ -n "${END_IDX:-}" ]]        && ARGS+=(--set "end_idx=${END_IDX}")
[[ "${OVERWRITE:-0}" == "1" ]] && ARGS+=(--set "overwrite=true")
[[ "${DRY_RUN:-0}" == "1" ]]   && ARGS+=(--dry-run)

[[ -n "${GPU:-}" ]] && export CUDA_VISIBLE_DEVICES="$GPU"

echo "=== errorprobe-vem | dataset=${DATASET} model=${MODEL:-<config>} subset=${SUBSET:-<all>} memory=${MEMORY:-stream} config=${CONFIG} ==="
exec "$PYTHON" -m errorprobe.sweep "${ARGS[@]}"
