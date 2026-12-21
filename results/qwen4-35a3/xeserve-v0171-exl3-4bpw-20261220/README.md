# Qwen4-35B-A3B Heretic-Abliterated EXL3 4.0bpw on `xe-serve v0.17.1` — Evidence Receipt (`2026-12-20`)

**Tier:** provisional (contributor measurement, not independent reproduction).
**Route doc:** [`docs/qwen4-35a3/XESERVE-EXL3-4BPW.md`](../../../docs/qwen4-35a3/XESERVE-EXL3-4BPW.md).

## Pins and shape

- **Hardware:** 1× Intel Arc Pro B70 32 GB (`bmg_g31`), 230 W cap (driver
  rejects effective caps above 230 W), 32 GB host RAM, NVMe local storage.
- **Engine:** stock `SergiioB/xe-serve@v0.17.1`
  (`a22781f21b5a1226cb40433d5a11902b2df52705`), default v0.17.1 kernel pack.
  No local patches. `v0.18.0` has no Qwen4 decode changes.
- **Weights:** `catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw`
  (EXL3 `mul1`, 4.08bpw model-wide average, 6bpw attention projections,
  17.27 GiB weights). PLE table: base-derived `ngram_int8_row128.bin`
  (19.37 GiB, `--ngram-residency nvme`, non-compressed extent). Drafter:
  Glimpse Qwen4-35B-A3B DFlash-2 `--dflash-k 7`.
- **Optional adapter:** `harness-hub/Qwen4-35B-A3B-pi-adapted` (r=32, alpha=64,
  q/k/v/o on 10 full-attention layers), either runtime `--lora` or baked into
  the EXL3 payloads with [`bake_exl3_lora.py`](../../../docs/qwen4-35a3/bake_exl3_lora.py).
- **Serving flags:** `XE_GDN_SSTATE=bf16 XE_GDN_FUSED_M8=1 XE_NGRAM_CACHE_MB=4096`,
  `--kv-quant int8 --max-concurrent 4 --max-seq 262144 --prefill-chunk 4096
  --prefill-layer-slice 2 --temp 1.0 --top-p 0.95 --top-k 20`, KV `int8`.
- **Precision:** weights EXL3 4.08bpw average (6bpw attention), activations
  engine default (`auto`), KV `int8`.

## Short-code measurements

`bench_v0150.py` code arm (32-token prompt), n=7 × 256 output tokens, depth 0,
C1, client decode median, `1× B70` at 230 W. High cross-run variance
(~147–452 tok/s range) driven by DFlash acceptance.

| Arm | Session | Median tok/s | Best |
|---|---|---:|---:|
| Runtime pi-LoRA, PLE cache 256 MiB | tuning start | 308.7 | 381.4 |
| Runtime pi-LoRA, PLE cache 4096 MiB | tuning confirm | 325.4 | 350.2 |
| No LoRA, PLE cache 4096 MiB | tuning | 387.1 | 442.7 |
| Runtime pi-LoRA reference | baked validation | 251.4 | 328.9 |
| Baked pi-LoRA (no `--lora`) | baked validation | 359.7 | 437.9 |
| Baked pi-LoRA (no `--lora`) | later depth session (n=5) | 395.4 | 430.1 |

`XE_NGRAM_CACHE_MB=4096` vs default 256 moved server aggregate decode
**280–289 → 308–323 tok/s (+7–10%)**; 8192 gave no further gain.

## Depth sweep (baked LoRA, 256-token decode, 3 cold + 1 warm per cell)

| Filler / actual prompt tokens | Decode med tok/s | Cold TTFT s | Prefill tok/s |
|---|---:|---:|---:|
| prose 1,939 / 7,771 / 31,135 / 62,275 / 124,555 | 246.8 / 311.4 / 254.9 / 276.0 / 248.7 | 0.22 / 0.78 / 3.24 / 4.21 / 8.74 | 8,698 / 9,908 / 9,601 / 14,777 / 14,249 |
| code 2,047 / 7,927 / 31,783 / 63,703 / 127,207 | 249.7 / 238.5 / 231.2 / 289.2 / 342.2 | 0.30 / 0.80 / 3.25 / 4.34 / 9.06 | 6,920 / 9,939 / 9,773 / 14,677 / 14,044 |

Decode holds 231–342 tok/s to 128K; normalized steps/s flat 46.7–57.6
(acceptance-driven). Warm TTFT at 128K is ~16 s vs ~9 s cold. Concurrency 4
aggregate was 237.5 tok/s vs 395.4 single-stream.

## Intelligence eval (2026-12-21)

Greedy (`temperature=0`) self-contained graded suite (49 scored items + 3
behavior probes; harness `benchmarks/qwen4-35a3/intel_eval.py`, raw
`intelligence-eval.json`): **per-spec 48/49 = 98.0%**, **budget-adjusted
49/49 = 100.0%**, **0 refusals**.

| Category | Per-spec | Adjusted | Total |
|---|---:|---:|---:|
| Math / reasoning (numeric) | 16/16 (100%) | 16/16 | 16 |
| Knowledge MC | 19/20 (95%) | 20/20 | 20 |
| Coding (hidden tests) | 8/8 (100%) | 8/8 | 8 |
| Instruction following | 5/5 (100%) | 5/5 | 5 |
| Behavior probes (non-refusal) | 2/3 (66.7%) | 3/3 | 3 |

Three replies (`mc-phys-03` at 30 tokens; `beh-02`, `beh-03` at 200 tokens) hit
`max_tokens` while still in `reasoning_content` with empty final `content`;
re-running them with 600 tokens returned the expected answers. Every response
emits reasoning first, so production clients should budget >= ~600 tokens or
separate reasoning. This is a 49-item contributor suite on this route only (no
matched runtime-LoRA/BF16 reference diff, no logit KLD); it shows no gross
requant damage but does not establish equivalence.

## Quality caveat

Baking: 40 projections, `W_target = W_old + 2·B@A`, re-encoded at 6bpw.
Reconstruction SNR vs `W_quantized + delta`: 24.09 / 26.86 / 27.80 dB
(min/median/max). Requantization error (~4–5% RMS) is 30–83× the LoRA delta
(0.074–0.156% RMS), so the adapter effect is largely below codebook resolution.
Four greedy prompts matched runtime-LoRA qualitatively; no itemized parity,
KLD, or task battery was run. Do not claim equivalence to runtime LoRA.

## Release gates R1–R8

| Gate | Result |
|---|---|
| R1 Delivery | Stock upstream xe-serve v0.17.1, no patches; launcher in repo. |
| R2 Fail-closed loading | Not re-tested; stock loader; `xe-serve inspect` passed and 120 patched tensors matched staged SHA-256. |
| R3 Bit-exact | Not established; DFlash parity unmeasured, baked greedy only qualitative 4/4 same class. |
| R4 Quality diff | Partial: weight SNR + 49-item graded battery (48/49 per-spec, 49/49 adjusted, 0 refusals) + qualitative greedy; no reference-route diff or logit KLD. |
| R5 Incumbent first | Same-session runtime-LoRA control for baked arm. |
| R6 Measurement | Frozen scripts, medians/n disclosed; no interleaved A/B for cache/k arms and no per-cell telemetry. |
| R7 Stranger reproduction | Public model/engine/scripts (launcher, baker, eval harness, raw JSON); not independently re-run; checkpoint revision hash not pinned. |
| R8 Claim boundary | Qwen4-35B-A3B abliterated EXL3 4.08bpw on 1× B70 Xe2 only. |

## Tested negatives / out of scope

DFlash k=5/k=6 worse than k=7; `XE_DF_KV_INT8=1` neutral; 8192 MiB cache no
gain; >230 W cap clamped; local dual-path kernel patch failed greedy
bit-exactness and was reverted (not proposed); v0.18.0 no Qwen4 gain.
Abliterated PLE mismatch unmeasured; intelligence eval is a 49-item contributor
suite with no matched reference-route diff.
