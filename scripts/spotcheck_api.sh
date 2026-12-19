#!/usr/bin/env bash
# Quick 2-sample API spot-check (verifies end-to-end 4-round + VEM commit/retrieve).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${MODEL:-gpt-4o}"
PYTHON="${PYTHON:-python3}"

"$PYTHON" -m errorprobe.predict \
  --backend openai \
  --model "$MODEL" \
  --model-name "$MODEL" \
  --input data/ww/algorithm-generated \
  --output outputs-spotcheck/ww/algorithm-generated/"$MODEL" \
  --gt without \
  --memory stream \
  --max-hypotheses 1 \
  --condensed-chars 10000 \
  --start_idx 0 \
  --end_idx 2 \
  --overwrite \
  $( [[ "$MODEL" == gpt-5* ]] && echo "--api-param max_completion_tokens=4096 --api-param reasoning_effort=none" || echo "--api-param max_tokens=512 --api-param temperature=1.0 --api-param top_p=0.95" )
