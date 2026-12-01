# Gemma-4-26B-A4B HF-INT4-G16: KV dtype and plugin backend A/B (2026-12-01)

Sanitized public receipt. Hostnames, private paths, device-node names and hardware-monitor names were removed. The measurements were not edited.

## Result

`--kv-cache-dtype fp8` caused the slow depth decode of the [2026-11-30 Gemma-4 generation](../hf-int4-g16-moe-gptq-20261130/SUMMARY.md). With only the KV dtype changed to `auto`, 8K decode went from **24.21 to 58.18 tok/s** (2.4x) and 8K prefill from 386 to 611 tok/s on the same checkpoint in the same session. Changing only the plugin backend from `native` to `auto` changed nothing. The 58.18 tok/s cell is in line with Exp 21 (55.60 tok/s at 8,133 tokens, plugin v0.2.0, different artifact). The cost of `auto`: half the KV capacity.

## Shape

| Field | Value |
|---|---|
| Model | `google/gemma-4-26B-A4B-it`, the 2026-11-30 HF-INT4-G16 MoE Full-H GPTQ export, the same bytes in every arm |
| Engine | `vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7` |
| Plugin | `vllm-hf-int4-g16-xpu` `a8851b2` (v0.4.0), clean tree, head checked inside every container |
| Hardware | one Intel Arc Pro B70, 230 W cap |
| Serving | `--max-model-len 32768 --max-num-seqs 8 --gpu-memory-utilization 0.90`, prefix cache off, tool parser `gemma4`, `HF_INT4_G16_MODE=auto`, XPU graphs on (`enforce_eager=False`, `FULL_AND_PIECEWISE`), attention backend `TRITON_ATTN` in every arm |
| Workload | concurrency 1, streaming chat, 256 output tokens, model-card sampling (`temperature 1.0`, `top_p 0.95`, `top_k 64`), seeds 4242 to 4244, n=3 per depth |
| Observer | client wall clock; decode tok/s = `(completion_tokens - 1) / (t_end - t_first_token)` |
| Order | A, B, C, A2, one container per arm, one session (08:28 to 08:58 UTC) |

## Arms

| Arm | Variable | KV tokens | 0K decode | 8K prefill | 8K decode | 8K decode cells |
|---|---|---:|---:|---:|---:|---|
| A control | `fp8`, `native` | 374,213 | 78.48 | 385.8 | **24.21** | 24.24, 24.21, 24.19 |
| B | KV `auto` | 187,123 | 86.03 | 611.0 | **58.18** | 58.18, 58.05, 58.37 |
| C | backend `auto` | 374,235 | 78.48 | 387.3 | **24.22** | 24.24, 24.22, 24.21 |
| A2 control repeat | `fp8`, `native` | 374,235 | 78.32 | 386.3 | **24.19** | (in the JSON) |

Rates in tok/s. Depth 8K is 7,271 prompt tokens; 0K is 71.

## Cause

Only the KV dtype moved the rate, so the time is in vLLM's fp8 KV path for this model on `TRITON_ATTN`. Which kernel inside that path costs the time was not profiled. The plugin backend is ruled out: arm C ran the same rates and the same served perplexity to every digit as the control.

## Served perplexity in these arms

| Arm | WT2 served | Code served | Offline W4A8 (WT2 / code) |
|---|---:|---:|---|
| A, C, A2 (`fp8`) | 791.38 | 56.71 | 891.10 / 53.95 |
| B (`auto`) | 1048.05 | 53.42 | 891.10 / 53.95 |

These numbers do not test quantization quality. The 2026-11-30 corpus rows have no BOS token, and Gemma needs one: the BF16 reference itself scores WT2 perplexity 723 on those rows, and RTN scores lower than BF16. In that regime a small numeric change (the KV dtype) moves WT2 perplexity by a third, on a small sample (4 rows, 2,044 scored tokens per domain). The BOS fix is the pending plugin v0.4.1 change (vllm-hf-int4-g16-xpu PR #1). A re-run on a BOS corpus will be recorded as a separate generation and tests this explanation.

## Host note

Arm B's served-perplexity check and depth cells overlapped a container running CPU-only tests on the same image (08:37:37Z to 08:44:27Z; load average 3.1 to 3.4, against 2.1 to 2.4 for the other arms). The GPU was not shared. A CPU-side perturbation cannot produce a 2.4x gain, and the card-side energy per 8K cell, which does not depend on client timing, fell from 5,173 to 5,303 J in the fp8 arms to 2,982 to 3,014 J in arm B. A clean B repeat was scripted but never launched: its launcher failed with `Permission denied` because the script was not executable.

## Not tested

- Depths above 8K for this A/B.
- Any quality difference between `fp8` and `auto` KV on a valid (BOS) eval.
- Other models, other attention backends, other vLLM images.
- Which kernel in the fp8 KV path costs the time.

## Files

| File | Content |
|---|---|
| `kv_dtype_backend_ab_sanitized.json` | Every arm: shape, per-cell rates, served-perplexity lines, SHA-256 of the raw depth JSON and server log |

Closed arm: [`DNR-049`](../../../docs/DO-NOT-REPEAT.md).
