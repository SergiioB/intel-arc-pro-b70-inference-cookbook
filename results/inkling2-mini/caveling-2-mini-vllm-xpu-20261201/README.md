# Caveling 2 Mini on Intel Arc Pro B70 (`vLLM XPU`, 2026-12-01)

Live single-card verification of [`caveman-so/caveling-2-mini`](https://huggingface.co/caveman-so/caveling-2-mini) (`rev 682ec7d2bd688d0e0195ef1f851f141940588a37`) on 1x Intel Arc Pro B70 (32 GB, display-sharing card, 230 W cap) via `vLLM XPU` + `vllm-inkling2-xpu` + PR #69186 + `INK2_CUTLASS_MOE=1` + `INK2_HYBRID_PREFIX_SDPA=1` + `INK2_ESIMD_DECODE_ATTN=1` + DSpark `k=7` + FP8 E4M3 KV (`mbt=1024`, `u=0.80` display-adapted, `--no-enable-prefix-caching`, `0.0` cache hits across all 26 requests).

## Files

- `tensor-census.json`: DNR-014 safetensors header census (`model-00001-of-00001.safetensors`: 1,244 tensors = 994 BF16, 154 F32, 48 F8_E4M3, 48 U8; `mtp.safetensors`: 54 BF16 tensors — exact structural match to `thinkingmachines/Inkling-2-Mini`).
- `summary.json`: aggregated medians, ranges, VRAM/KV figures, and quality outcomes.
- `cells-e09.jsonl`: 12 cold-cache runs (`0K`, `8K`, `32K`, `64K` × `n=3`, `temperature=1.0`, `top_p=1.0`, `reasoning_effort=0.9`, `max_tokens=2048`).
- `cells-e02.jsonl`: 6 cold-cache finished-answer runs (`0K`, `8K` × `n=3`, `temperature=1.0`, `top_p=1.0`, `reasoning_effort=0.2`, `max_tokens=2048`).
- `quality.jsonl`: 8/8 deterministic quality & capability tasks (`temperature=0`, `reasoning_effort=0.2`) — arithmetic, JSON string manipulation, executable Python code, Inkling structured tool calling, 32K & 64K needle retrieval, and multimodal Vision OCR + shape counting.

## Release-gate record (R1–R8)

| Gate | Result | Evidence and boundary |
|---|---|---|
| R1 Delivery | Pass for the tested route | Unmodified official `caveman-so/caveling-2-mini@682ec7d2` served on the existing `vllm-inkling2-xpu` + PR `#69186` + opt-in CUTLASS Xe2 / ESIMD / Hybrid SDPA stack; zero new engine patches. |
| R2 Fail-closed loading | Pass (header census) | `tensor-census.json` verified 1,244 model tensors (`BF16`/`F32`/`F8_E4M3`/`U8`) + 54 `BF16` DSpark tensors with zero unknown formats (`DNR-014`). |
| R3 Bit-exact controls | Unmeasured for DSpark | DSpark `k=7` speculative decoding is probabilistic and not claimed lossless (`drafted == serial` unmeasured, matching base Inkling 2 Mini). |
| R4 Quality diff | Partial (standalone 8/8 PASS) | Standalone deterministic suite passed 8/8 (exact arithmetic, JSON, executed Python, Inkling tool call, 32K & 64K needle recall, Vision OCR + count). No same-session paired KLD or item diff against base `Inkling-2-Mini` was run on this host. |
| R5 Incumbent first | Not a speedup claim | Measured on display-sharing `card0` (`gmu=0.80`, `mbt=1024`, FP8 KV); absolute generation measurement, not a same-shape speedup claim over the Nov 22 non-display `mbt=2048` BF16-KV base table. |
| R6 Measurement | Pass for absolute ladder | Quiet CPU, `n=3` model-card sampling (`temp=1.0`, `top_p=1.0`), `0.0` cache hits across all 26 requests, per-cell power, energy, temperature, and DSpark acceptance recorded. |
| R7 Stranger reproduction | Partial | Exact HF repo/revision, vLLM commit wheel, plugin commit, opt-in flags, and sanitized receipts are public; one host, one operator, not independently reproduced (`provisional`). |
| R8 Claim boundary | Pass for scope | Single Intel Arc Pro B70 (32 GB, display-sharing `card0`, 230 W cap) only; no B60, multi-card, or >64K measured claim for Caveling 2 Mini. |
