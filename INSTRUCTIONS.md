# Run Instructions: Filling the ErrorProbe + Verified Episodic Memory Rebuttal Tables

This guide lists the **exact commands** to run with an OpenAI (or OpenAI-compatible) API key so we can fill the **ErrorProbe + Verified Episodic Memory (VEM)** rows needed for our rebuttal to Reviewer `edBq` (W3).

> **Already done on our local GPUs (no need to run):** `Qwen3.5-9B` and `DeepSeek-8B`.  
> **Needed via API:** `GPT-5` (or `GPT-5.1`) and `GPT-4o` in the **without-GT** setting (`gt: without`, already the default).

---

## 0. One-Time Setup & 2-Sample Sanity Check (~1 min)

```bash
git clone https://github.com/dourofficer/errorprobe.git
cd errorprobe

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Keyless unit test (verifies VEM gate + retrieval logic)
python3 tests/test_vem.py

# 2) Export your API key
export OPENAI_API_KEY="sk-..."

# 3) 2-sample live API spot-check (costs pennies; verifies your key & model ID)
MODEL=gpt-4o bash scripts/spotcheck_api.sh
MODEL=gpt-5.1 bash scripts/spotcheck_api.sh
# Clean up spotcheck folder once verified:
rm -rf outputs-spotcheck
```

### Important Note on `gpt-5` vs `gpt-5.1` and Custom Endpoints
- OpenAI deprecated raw `gpt-5` on `2026-12-11` (`model_not_found` on the direct OpenAI API).
  - If your API key/proxy **still serves `gpt-5`**, use `MODEL=gpt-5` below (exact match to Table 13).
  - If you are on the **direct OpenAI API**, use `MODEL=gpt-5.1` below (already configured in `configs/*-api.yaml` with `reasoning_effort: none`).
- If you use a **third-party OpenAI-compatible proxy** (e.g., OpenRouter / OneAPI / custom gateway), add `base_url: "https://your-endpoint/v1"` under `model_specs.<model>` in `configs/ww-api.yaml`, `configs/traceelephant-api.yaml`, and `configs/correct-error-api.yaml`.

---

## 1. Priority 1 (Must-Have): Table 13 — `GPT-5` / `GPT-5.1` on `Who&When` + `TraceElephant`

These **360 trajectories** directly answer Reviewer `edBq` W3 (competitiveness against GPT-5 ErrorProbe with Verified Episodic Memory).  
*(You can run `Who&When` and `TraceElephant` in two separate terminals in parallel since they have separate output dirs and separate memory banks.)*

```bash
# Set to "gpt-5" if your endpoint serves gpt-5, otherwise "gpt-5.1"
M5="gpt-5.1"

# 1A. Who&When (184 trajectories: 126 WW-AG + 58 WW-HC) -- HIGHEST PRIORITY
DATASET=ww MODEL="$M5" bash scripts/run.sh

# 1B. TraceElephant (176 trajectories: 85 TE-Cap + 91 TE-Mag)
DATASET=traceelephant MODEL="$M5" bash scripts/run.sh
```

**Estimated calls:** `~5-11` API calls per trajectory (~2,500 calls total for all 360 trajectories). Runs are **sequential per subset** (required by ErrorProbe Algorithm 1 so memory updates after each trajectory) and **fully resumable** (if interrupted, re-run the exact same command; finished `<id>.json` files and `_memory.json` are preserved).

---

## 2. Priority 2 (Recommended): Table 1 — `GPT-4o` on `Who&When` + `TraceElephant`

Same **360 trajectories** using `gpt-4o` (fills the `GPT-4o` ErrorProbe + VEM comparison for Table 1):

```bash
# 2A. Who&When (184 trajectories)
DATASET=ww MODEL=gpt-4o bash scripts/run.sh

# 2B. TraceElephant (176 trajectories)
DATASET=traceelephant MODEL=gpt-4o bash scripts/run.sh
```

---

## 3. Priority 3 (Optional / Budget-Permitting): Table 1 — `GPT-4o` on `Correct-Error`

`Correct-Error` has **2,226 trajectories** across 7 pools (`arc`, `gaia`, `hotpot`, `math500`, `mmlu_pro`, `musique`, `wikimqa`). In our paper, `GPT-5` is excluded from `CE` due to cost (Appendix C.2), so **only `gpt-4o`** applies here. Skip this section if API budget/time is tight.

```bash
# Run all 7 CE subsets (or run subsets in parallel across terminals via SUBSET=...)
DATASET=correct-error MODEL=gpt-4o bash scripts/run.sh

# Optional: speed up by running subsets concurrently in separate terminals:
# DATASET=correct-error SUBSET=arc      MODEL=gpt-4o bash scripts/run.sh
# DATASET=correct-error SUBSET=gaia     MODEL=gpt-4o bash scripts/run.sh
# DATASET=correct-error SUBSET=hotpot   MODEL=gpt-4o bash scripts/run.sh
# DATASET=correct-error SUBSET=math500  MODEL=gpt-4o bash scripts/run.sh
# DATASET=correct-error SUBSET=mmlu_pro MODEL=gpt-4o bash scripts/run.sh
# DATASET=correct-error SUBSET=musique  MODEL=gpt-4o bash scripts/run.sh
# DATASET=correct-error SUBSET=wikimqa  MODEL=gpt-4o bash scripts/run.sh
```

---

## 4. Generate the Exact Tables to Send Back

Once the runs finish, run `errorprobe.report`. It automatically reproduces the **exact 3-seed test splits** used in SOAP Tables 1 & 13 (`WW-AG`: `[3,4,5]`, `WW-HC`: `[13,14,15]`, `TE-Cap`: `[22,23,24]`, `TE-Mag`: `[15,16,17]`, `CE`: `[17,18,19]` macro-averaged over 7 pools) **and** the 100% full-dataset accuracy:

```bash
python3 -m errorprobe.report \
  --data-dir data/ww \
  --pred-root outputs-nogt/ww \
  --out-json results_ww.json

python3 -m errorprobe.report \
  --data-dir data/traceelephant \
  --pred-root outputs-nogt/traceelephant \
  --out-json results_te.json

# Only if you also ran Priority 3 (Correct-Error):
python3 -m errorprobe.report \
  --data-dir data/correct-error \
  --pred-root outputs-nogt/correct-error \
  --out-json results_ce.json
```

**What to send back:**
1. The printed stdout from `errorprobe.report` above (verify `done` shows `126/126`, `58/58`, `85/85`, `91/91`, and `ret/com` is non-zero).
2. `results_ww.json`, `results_te.json` (and `results_ce.json` if run).
3. *(Optional, for archival)* Zip of `outputs-nogt/`.

---

## 5. Target Rebuttal Table Being Filled (Without GT, Step@1 % on Table 1/13 3-Seed Splits)

| Method | Model / Judge | `WW-AG` | `WW-HC` | `TE-Cap` | `TE-Mag` | `CE` (optional) |
|---|---|---:|---:|---:|---:|---:|
| ErrorProbe (Table 1, memory off) | `Qwen3.5-9B` | 39.68 | 21.84 | 23.26 | 20.29 | 55.03 |
| ErrorProbe + VEM *(done locally)* | `Qwen3.5-9B` | 42.33 | 21.84 | 22.48 | 18.12 | — |
| ErrorProbe (Table 1, memory off) | `GPT-4o` | 38.62 | 21.84 | 27.13 | 28.26 | 59.52 |
| **ErrorProbe + VEM (Priority 2 / 3)** | **`GPT-4o`** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** |
| ErrorProbe (Table 13, memory off) | `GPT-5` | 49.21 | 16.09 | 26.36 | 20.29 | — |
| **ErrorProbe + VEM (Priority 1)** | **`GPT-5` / `GPT-5.1`** | **[TBD]** | **[TBD]** | **[TBD]** | **[TBD]** | — |
| **SOAP (ours, Table 1)** | `Qwen3.5-9B` | **47.62** | **34.48** | **35.66** | **23.19** | **61.78** |
| **SOAP (ours, Table 1)** | `DeepSeek-8B` | **45.50** | **28.74** | **42.64** | **30.43** | **64.68** |
