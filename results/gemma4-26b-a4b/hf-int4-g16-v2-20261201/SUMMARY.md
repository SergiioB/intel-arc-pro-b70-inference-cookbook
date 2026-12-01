# Gemma-4-26B-A4B-it HF-INT4-G16 v2 (`v0.4.1` chat-template GPTQ + `--kv-cache-dtype auto`) — Sanitized Summary

## Run shape

| Field | Value |
|---|---|
| Date | `2026-12-01` |
| Hardware | `1× Intel Arc Pro B70 (32 GB)`, `230 W` power cap, single stream |
| Engine image | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` |
| Plugin | [`vllm-hf-int4-g16-xpu@v0.4.1`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/releases/tag/v0.4.1) (`6bc9aad4a70967d2ce0335219fca0291cfa06c82` tested -> rebased to `f24153dd8a19c511a889db622743f049ae06f4a7` on `main`; GPU pytest `970 passed, 1 skipped, 0 failed`) |
| Base model | `google/gemma-4-26B-A4B-it` revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Public HF artifact | [`SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ`](https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ) revision `f216daa33b3b58263e8f168c53cbbcaf9755dc31` (`17/17` files verified by SHA-256) |
| Format & quantizer | `hf_int4_g16/2` (`xe2_dpas_native_v1`), `full_h_uncentered_gptq_v1`, `--chat-template` corpus (`eval_start_pos = 19`), `--min-expert-tokens auto` (`2,816`) |
| Quantized inventory | `205` dense linears + `11,520` routed expert matrices (`9,919` GPTQ-solved, `1,806` = `602/3,840` cold experts on RTN, `0` stability-guard fallbacks); embeddings, routers, norms, `layer_scalar` BF16 |
| Serving flags | `HF_INT4_G16_BACKEND=native HF_INT4_G16_MODE=auto --max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90 --kv-cache-dtype auto --no-enable-prefix-caching --trust-remote-code --enable-auto-tool-choice --tool-call-parser gemma4` |
| Session design | Same-session interleaved `GPTQ_1 -> RTN_ctrl -> GPTQ_2` on one idle card (`230 W`) |

## 1. Offline causal KL & perplexity (`v2_gptq_kl_sanitized.json`)

Evaluated on chat-template-wrapped held-out rows (`eval_start_pos = 19` for WT2/Code, single-turn chat rows with `add_generation_prompt=True` and no mid-sequence `<bos>` for OOD Chat). `V2_GPTQ_AUTO` matches live MoE serving (`HF_INT4_G16_MODE=auto`: dense `W4A8` + routed experts `W4A16`).

| Arm | WT2 KL | WT2 PPL | WT2 top-1 | Code KL | Code PPL | Code top-1 | OOD Chat KL | OOD Chat top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16_reference` | `0.0000` | `25.49` | `100.00%` | `0.0000` | `12.17` | `100.00%` | `0.0000` | `100.00%` |
| `RTN_W4A16` | `0.1438` | `26.01` | `88.49%` | `0.1863` | `12.94` | `88.79%` | `1.3569` | `71.36%` |
| `V2_GPTQ_W4A16` | `0.0451` | `24.86` | `93.61%` | `0.0555` | `12.15` | `94.07%` | `0.4136` | `83.83%` |
| **`V2_GPTQ_AUTO`** | **`0.0460`** | **`24.90`** | **`93.61%`** | **`0.0561`** | **`12.16`** | **`94.02%`** | **`0.4512`** | **`83.78%`** |

Paired 32-token block-bootstrap 95% confidence intervals (`V2_GPTQ_AUTO - RTN_W4A16`):
- **WT2:** `−0.0977` (`−68.0%`), 95% CI `[−0.1266, −0.0745]`, `P(A < B) = 1.000`
- **Code:** `−0.1302` (`−69.9%`), 95% CI `[−0.1592, −0.1037]`, `P(A < B) = 1.000`
- **OOD Chat:** `−0.9057` (`−66.7%`), 95% CI `[−1.1263, −0.6989]`, `P(A < B) = 1.000`

Dense W4A8 prefill overhead vs `V2_GPTQ_W4A16` (`V2_GPTQ_AUTO - V2_GPTQ_W4A16`) is statistically indistinguishable from zero on WT2 (`+0.0010`, `p = 0.275`) and Code (`+0.0007`, `p = 0.350`).

## 2. Served vs offline perplexity parity (`served_ppl_sanitized.json`, tol `1.0%`)

| Serving boot | Offline comparison arm | WT2 served vs offline (rel diff) | Code served vs offline (rel diff) | Verdict |
|---|---|---:|---:|---|
| `GPTQ_1` | **`V2_GPTQ_AUTO`** | `24.7174` vs `24.9014` (`0.739%`) | `12.2540` vs `12.1614` (`0.761%`) | **PASS** |
| `GPTQ_2` | **`V2_GPTQ_AUTO`** | `24.7174` vs `24.9014` (`0.739%`) | `12.2540` vs `12.1614` (`0.761%`) | **PASS** |
| `RTN_ctrl` | `RTN_W4A16` | `26.0911` vs `26.0070` (`0.323%`) | `13.0644` vs `12.9371` (`0.983%`) | **PASS** |

For completeness, `GPTQ_1` vs `V2_GPTQ_W4A16` also passes (`0.571%` WT2, `0.869%` Code), while `GPTQ_1` vs `V2_GPTQ_W4A8` (which erroneously quantizes routed experts to W4A8 offline) slightly misses on Code (`1.041%`), confirming `V2_GPTQ_AUTO` as the faithful MoE parity arm.

## 3. Paired 26-item quality + tool-calling battery (`eval_*`, `diff_*`)

Greedy decoding (`seed = 4242`) via `tools/eval-diff/eval_diff_and_tools.py`:

| Arm | Overall | `code` | `exact` | `logprob` | `multiturn` | `tool` |
|---|---:|---:|---:|---:|---:|---:|
| `RTN_ctrl` | `17/26` | `2/2` | `3/5` | `4/4` | `3/3` | `5/12` |
| **`GPTQ_1`** | **`20/26`** | `2/2` | `4/5` | `4/4` | `3/3` | `7/12` |
| **`GPTQ_2`** | **`20/26`** | `2/2` | `4/5` | `4/4` | `3/3` | `7/12` |

- **`RTN_ctrl` -> `GPTQ_1` (`diff_rtn_vs_gptq1_sanitized.md`):** **`3` fixed, `0` broken** (`exact.string.transform`, `tool.email.arrays_and_body`, `tool.refusal.no_applicable_tool`); logprob top-1 agreement `8/8 = 1.0`, mean top-k KL `2.01e-8`.
- **`GPTQ_1` -> `GPTQ_2` (`diff_gptq1_vs_gptq2_sanitized.md`):** **`0` fixed, `0` broken** (100% deterministic across independent container boots).
- Remaining 6 misses in both `GPTQ_1` and `GPTQ_2` are disclosed verbatim in `diff_rtn_vs_gptq1_sanitized.md` (`exact.arith.sumsq384` plus five `tool.*` items).

## 4. Interleaved depth ladder (`depth_interleaved_sanitized.json`)

Model-card sampling (`temperature 1.0`, `top_p 0.95`, `top_k 64`), `256` output tokens, `n = 3` medians, cold prefix cache, `--kv-cache-dtype auto`:

| Arm | `0K` (71 tok) decode / TTFT / prefill / J/tok | `8K` (7,271 tok) decode / TTFT / prefill / J/tok | `32K` (28,766 tok) decode / TTFT / prefill / J/tok |
|---|---|---|---|
| **`GPTQ_1`** | **`86.04 tok/s`** / `0.0689 s` / `1,030.6` / `2.04` | **`58.24 tok/s`** / `11.91 s` / `610.4` / `11.81` | **`40.49 tok/s`** / `152.30 s` / `188.9` / `112.45` |
| `RTN_ctrl` | `85.83 tok/s` / `0.0688 s` / `1,031.9` / `2.04` | `58.23 tok/s` / `11.90 s` / `610.8` / `11.80` | `40.62 tok/s` / `152.38 s` / `188.8` / `112.27` |
| **`GPTQ_2`** | **`86.02 tok/s`** / `0.0679 s` / `1,045.6` / `2.04` | **`58.24 tok/s`** / `11.89 s` / `611.5` / `11.79` | **`40.56 tok/s`** / `151.48 s` / `189.9` / `111.64` |

Versus the superseded `2026-11-30` `--kv-cache-dtype fp8` run (`78.49 / 24.18 / 10.90 tok/s`), serving with `--kv-cache-dtype auto` increases decode speed by `+9.6%` at `0K`, **`2.41×` at `8K`**, and **`3.71×` at `32K`**, while cutting 32K request energy from `202.2` to `112.45 J/token` (`−44%`).

## 5. Export integrity & files in this bundle

- `manifest_and_gates_sanitized.json`: driver timeline, `PASS: 35923/35923 tensor payloads and 10/10 non-weight files match bit-for-bit`, pack/unpack check, and SHA-256 digests of all 19 raw source receipts.
- `v2_gptq_kl_sanitized.json`, `served_ppl_sanitized.json`, `eval_gptq_1_sanitized.json`, `eval_rtn_ctrl_sanitized.json`, `eval_gptq_2_sanitized.json`, `diff_rtn_vs_gptq1_sanitized.{md,json}`, `diff_gptq1_vs_gptq2_sanitized.{md,json}`, `depth_interleaved_sanitized.json`.
