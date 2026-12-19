# ErrorProbe + Verified Episodic Memory (Standalone Reproduction)

Self-contained reproduction of **ErrorProbe** (*"Towards Self-Improving Error Diagnosis in Multi-Agent Systems"*, Li et al., ACL Findings 2026, `arXiv:2604.17658`), including **Verified Episodic Memory (VEM)**, datasets (`Who&When` and `TraceElephant`), and evaluation scripts matching SOAP Table 1 / Table 13 splits.

## What Is Included

- **Full 4-round ErrorProbe pipeline (Section 4 & Algorithm 1):**
  1. MAST-guided structural decomposition & step-level anomaly tagging (`errorprobe/tagger.py`)
  2. Symptom-driven backward dependency tracing & context condensation (`errorprobe/graph.py`)
  3. Strategist -> Investigator -> Arbiter diagnosis team (`errorprobe/team.py`)
  4. **Verified Episodic Memory (VEM)** (`errorprobe/memory.py`):
     - Strict Verification Gate (Eq. 2): commits verified, novel & robust diagnoses with confidence `c >= tau` (`tau = 0.70`, Table 3).
     - Relevance Scoring & Retrieval (Eq. 3): `S(x, e) = Sim(s_x, s_e) * S_RFI(e)` requiring exact MAST failure-mode match, cold-start similarity threshold `tau_ret = 0.75` (Section 4.4), and top-`k` (`k = 5`, Table 3) retrieval injected into the Strategist prompt (`VERIFIED FAILURE PATTERNS FROM PAST DIAGNOSES`).
- **Compatible Backends:**
  - OpenAI / OpenAI-compatible APIs: `gpt-4o`, `gpt-5` (if served by your endpoint), `gpt-5.1` (`--backend openai`, supports custom `--api-base-url`)
  - Local open-weight models: `Qwen3.5-9B`, `DeepSeek-R1-Distill-Llama-8B` via HuggingFace Transformers (`--backend hf`, no vLLM required) or vLLM (`--backend vllm`)
  - Keyless deterministic test backend (`--backend dummy`)
- **Bundled Data & Assets:**
  - `data/ww/{algorithm-generated,hand-crafted}` (`126` and `58` trajectories)
  - `data/traceelephant/{captain,magentic}` (`85` and `91` trajectories)
  - `data/correct-error/{arc,gaia,hotpot,math500,mmlu_pro,musique,wikimqa}` (`2,226` trajectories across 7 pools)
  - `assets/mast/` (14 MAST taxonomy definitions) & `assets/tokenizers/deepseek-8b/`

> **Note on `gpt-5` vs `gpt-5.1`:** OpenAI deprecated raw `gpt-5` on `2026-12-11` (`model_not_found` on the direct OpenAI API). `configs/*-api.yaml` includes both `gpt-5` (with `reasoning_effort: minimal`, if your API proxy still serves `gpt-5`) and `gpt-5.1` (with `reasoning_effort: none`, works directly on OpenAI's API).

## Quickstart (API Run for Your Friend)

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify installation (keyless)

```bash
python3 tests/test_vem.py
```

### 3. Set API key and run a 2-sample spot-check

```bash
export OPENAI_API_KEY="sk-..."
MODEL=gpt-4o bash scripts/spotcheck_api.sh
MODEL=gpt-5.1 bash scripts/spotcheck_api.sh
```

### 4. Run the full API benchmarks (resumable per trajectory)

```bash
# Who&When (126 WW-AG + 58 WW-HC = 184 trajectories)
DATASET=ww MODEL=gpt-4o bash scripts/run.sh
DATASET=ww MODEL=gpt-5.1 bash scripts/run.sh
# (or MODEL=gpt-5 if your endpoint still serves gpt-5)

# TraceElephant (85 TE-Cap + 91 TE-Mag = 176 trajectories)
DATASET=traceelephant MODEL=gpt-4o bash scripts/run.sh
DATASET=traceelephant MODEL=gpt-5.1 bash scripts/run.sh

# Correct-Error (2,226 trajectories across 7 pools; Table 1 runs GPT-4o / open models)
DATASET=correct-error MODEL=gpt-4o bash scripts/run.sh
```

Every finished trajectory writes `outputs-nogt/<dataset>/<subset>/<model>/errorprobe_vem/<id>.json` plus the persisted memory bank `_memory.json`. If a run is interrupted, simply re-run the exact same command to resume cleanly without losing memory state or already-finished trajectories.

To use a custom OpenAI-compatible proxy/base URL, add `base_url: https://...` under `model_specs.<model>` in `configs/ww-api.yaml`, `configs/traceelephant-api.yaml`, and `configs/correct-error-api.yaml`.

### 5. Evaluate results (SOAP Table 1/13 3-seed test splits + full dataset)

```bash
python3 -m errorprobe.report --data-dir data/ww --pred-root outputs-nogt/ww
python3 -m errorprobe.report --data-dir data/traceelephant --pred-root outputs-nogt/traceelephant
python3 -m errorprobe.report --data-dir data/correct-error --pred-root outputs-nogt/correct-error
```

This prints:
- `step@1(T1-3s)` & `agent@1(T1-3s)`: mean +/- std over the exact 3 test seeds used in SOAP Tables 1 & 13 (`WW-AG`: `[3,4,5]`, `WW-HC`: `[13,14,15]`, `TE-Cap`: `[22,23,24]`, `TE-Mag`: `[15,16,17]`)
- `step@1(full)`: accuracy over 100% of the corpus
- `ret/com`: number of trajectories that retrieved memory patterns / committed new verified entries to VEM

## Running Local Open-Weight Models (`Qwen3.5-9B`, `DeepSeek-8B`)

Install local dependencies (`pip install torch transformers accelerate`), then run:

```bash
DATASET=ww MODEL=qwen3.5-9b GPU=0 bash scripts/run.sh
DATASET=traceelephant MODEL=qwen3.5-9b GPU=0 bash scripts/run.sh
DATASET=ww MODEL=deepseek-8b GPU=0 bash scripts/run.sh
DATASET=traceelephant MODEL=deepseek-8b GPU=0 bash scripts/run.sh
```

If you already have cached Round-1 outputs (`errorprobe_paper/`), pass `REUSE_ROUND1_ROOT=/path/to/outputs-nogt/ww` to skip redundant Round-1 calls (since Phase 1 does not depend on memory `M_{t-1}`) while running Rounds 2-4 with full sequential VEM.
