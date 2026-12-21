# Qwen4-35B-A3B Heretic-Abliterated EXL3 4.0bpw on `xe-serve v0.17.1` (1× B70)

**Evidence tier: provisional.** Measurements come from the contributor's
`1× Intel Arc Pro B70 32 GB` (`bmg_g31`, 230 W cap), stock `xe-serve v0.17.1`,
and third-party EXL3/abliterated weights. They are not independent-lab
reproduction and not a quality-equivalence claim.

## Delta and compatibility boundary

| Field | Value |
|---|---|
| Family / route | `qwen4-35a3` / `xe-serve` v0.17.x EXL3 4.0bpw, DFlash-2 `k=7`, optional baked pi-LoRA |
| What this adds | A second Qwen4 serving route beside the `v0.3.1 XeBit4` route: a 4.08bpw EXL3 artifact, Glimpse DFlash-2 speculation, `XE_NGRAM_CACHE_MB=4096` PLE NVMe row cache, a baked-LoRA variant that avoids runtime `--lora` fusion loss, and a 2K–128K depth/concurrency sweep. |
| Engine | Stock [`SergiioB/xe-serve@v0.17.1`](https://github.com/SergiioB/xe-serve/releases/tag/v0.17.1), commit `a22781f21b5a1226cb40433d5a11902b2df52705`, default v0.17.1 kernel pack. No local patches proposed. `v0.18.0` (released 2026-12-20) adds no Qwen4 decode changes; upgrading is not a speed change. |
| Artifact | [`catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw`](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw) — EXL3 `mul1`, 4.08bpw model-wide average (`17.27 GiB` weights; attention q/k/v/o projections are 6bpw, 40 layers), plus `19.37 GiB` `ngram_int8_row128.bin` (base-model-derived PLE table). |
| Optional adapter | [`harness-hub/Qwen4-35B-A3B-pi-adapted`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted): r=32, alpha=64, scale 2.0, q/k/v/o on the 10 full-attention layers. Either runtime `--lora` or weights baked offline with [`bake_exl3_lora.py`](bake_exl3_lora.py). |
| Topology | `1× B70`, C1 for throughput claims. 230 W is the driver-enforced ceiling: writes above 230 W return success but read back 230 W. |
| Precision disclosure | Weights: EXL3 4.08bpw average (6bpw attention). Activations: engine default (`auto`, INT8 prefill for ≤5bpw experts). KV cache: `--kv-quant int8`. |
| Claim kind | SKU-specific serving speed on B70 Xe2 + one portable observation about LoRA baking cost. |
| Supersedes | Nothing. The `v0.3.1 XeBit4` route remains valid on its own stack; do not mix numbers. |

## Launch

```bash
# 1. Stock v0.17.1 engine
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
git checkout v0.17.1   # a22781f21b5a1226cb40433d5a11902b2df52705
./install.sh

# 2. Model, PLE table, and Glimpse Qwen4 DFlash-2 drafter
hf download catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw \
  --local-dir "$HOME/models/qwen4-abliterated-exl3-4.0"
# Place ngram_int8_row128.bin on a NON-compressed local extent (see warnings).
# Obtain the Glimpse Qwen4-35B-A3B DFlash-2 drafter via xe-serve's addon flow.

# 3. Serve (helper: benchmarks/qwen4-35a3/launch-xeserve-exl3.sh)
MODEL="$HOME/models/qwen4-abliterated-exl3-4.0" \
NGRAM_TABLE="$HOME/models/PLE/ngram_int8_row128.bin" \
DFLASH="$HOME/.local/share/xe-serve/addons/Qwen4-35B-A3B-Dflash2" \
benchmarks/qwen4-35a3/launch-xeserve-exl3.sh
```

Equivalent core command:

```bash
XE_GDN_SSTATE=bf16 XE_GDN_FUSED_M8=1 XE_NGRAM_CACHE_MB=4096 \
xe-serve serve \
  --model "$MODEL" \
  --ngram-table "$NGRAM_TABLE" \
  --ngram-residency nvme \
  --dflash "$DFLASH" --dflash-k 7 \
  --kv-quant int8 --max-concurrent 4 --max-seq 262144 \
  --prefill-chunk 4096 --prefill-layer-slice 2 \
  --temp 1.0 --top-p 0.95 --top-k 20 --port 8000
```

Key flags and environment:

- `XE_NGRAM_CACHE_MB=4096` raises the PLE NVMe direct-mapped row cache from the
  256 MiB default. On the same server, aggregate decode moved **280–289 →
  308–323 tok/s (+7–10%)**; 8192 MiB gave no further gain (median 337.5 vs 387.1
  in the same sweep's no-LoRA arm) and wastes RAM. This is the one permanent
  tuning win retained from the session.
- Keep `--ngram-residency nvme` on hosts where the 19.37 GiB table plus 4 GiB
  headroom does not fit in RAM. Put the table on a non-compressed filesystem
  extent: on btrfs `compress=zstd`, `O_DIRECT` lookups took ~90 ms/op
  (compressed extent decompression per 4 KB read) and collapsed decode until
  `compress=` was cleared for that file.
- Keep `--exl3-prefill-dtype auto` (adding explicit `int8` bypasses the fast
  MoE prefill path at ≤5bpw) and `--dflash-k 7` (adaptive-K is on by default).
- `--prefill-chunk 8192` was rejected upstream for B70 agent workloads;
  `--prefill-chunk 4096` is the measured setting.

## Measurements — short-code bench

Method: `bench/bench_v0150.py`, `BENCH_PROMPT=code`, `BENCH_N=7`,
`BENCH_MAXTOK=256`, `BENCH_DEPTH=0`, C1, client decode median (32-token code
prompt, model-card sampling `T=1.0, top_p=0.95, top_k=20`, `1× B70` at 230 W,
KV `int8`). Cross-run variance is large (runs range ~147–452 tok/s as DFlash
acceptance tracks output content), so treat values from different sessions as
context, not a controlled A/B.

| Config (xe-serve v0.17.1) | Session | Median tok/s | Best | Notes |
|---|---|---:|---:|---|
| Runtime pi-LoRA, 256 MiB PLE cache | tuning start | 308.7 | 381.4 | LoRA disables fused QSA/GDN paths |
| Runtime pi-LoRA, 4096 MiB PLE cache | tuning confirm | 325.4 | 350.2 | 321.8–325.4 across later sessions |
| No LoRA, 4096 MiB PLE cache | tuning | 387.1 | 442.7 | largest single lever |
| Runtime pi-LoRA reference | baked validation session | 251.4 | 328.9 | same-session control |
| **Baked pi-LoRA, no `--lora`** | baked validation session | **359.7** | **437.9** | +43% median vs same-session runtime-LoRA ref; server median 359.5 |
| Baked pi-LoRA, no `--lora` | later depth session | 395.4 | 430.1 | n=5 single-stream block |

The runtime-LoRA vs baked comparison is same-session with one variable changed
(`--lora` removed after offline baking). The absolute reference medians varied
between sessions (runtime-LoRA ~325 in tuning vs 251.4 in the validation
session), so the defensible claim is the direction and rough size, not an exact
percentage across all sessions. Across the tuning session, runtime LoRA cost
about **16% median / ~5% aggregate** versus no LoRA.

## Runtime LoRA vs baked LoRA

Loading an active LoRA with `--lora` disables fused QSA/GDN output-Hadamard,
shared-expert folds, and fused GDN M1/M8 fast paths in `xe-serve` (source
`src/qwen4_model.cpp`), losing more than the modest draft-acceptance gain.
Remove `--lora` and `--lora-scale` to use the baked weights.

Baking procedure ([`bake_exl3_lora.py`](bake_exl3_lora.py)):

1. Decode each of the 40 attention projections' EXL3 `mul1` tensors
   (`trellis`/`suh`/`svh`, bits2=12 → 6bpw) with the exact pure-NumPy codec in
   `xe-serve/tools/quantize_glm5_mtp_exl3.py`.
2. `W_target = W_old + 2.0 × (B @ A)` in FP32 (alpha/r = 64/32).
3. Re-encode `W_target` to EXL3 `mul1` 6bpw with the same trellis geometry and
   `0x83DCD12D` codebook (beam 16, seam beam 64; ~22 min on 4 workers). Shapes,
   dtypes, headers, offsets and `quantization_config.json` are unchanged; only
   tensor payload bytes are patched in place after backing up all 120 original
   payloads and writing a restore script.
4. Validation per projection: decode(new) vs `decode(original) + 2·B@A`:
   **24.09 / 26.86 / 27.80 dB SNR** (min / median / max across 40 projections),
   worst `layers.31.self_attn.o_proj` 24.09 dB; C++ decoder matches Python SNR.

**Quantization caveat (important).** The LoRA delta is only 0.074–0.156% RMS of
the attention weight RMS, while one EXL3 6bpw requantization pass has ~4–5% RMS
error (mean |err| 0.0009–0.0018 against weight RMS ~0.028) — 30–83× larger than
the LoRA delta. The baked checkpoint is effectively a fresh 6bpw quantization of
`W_quantized + delta`; the tiny systematic adapter component is largely below
the codebook resolution. Greedy (`T=0`) outputs on 4 prompts were coherent and
matched the runtime-LoRA reference qualitatively (same algorithms and prose
structure), but no itemized output-parity or perplexity diff against runtime
LoRA was run. Treat baked weights as “abliterated 6bpw EXL3 serving without
`--lora` overhead”, not as bit-equivalent runtime LoRA.

## Context-depth sweep

Method: `bench/bench_context.py`, 256-token decode, `1× B70` at 230 W, live
server with baked LoRA and no restarts; 3 cold runs with unique salt plus 1 warm
run per depth; client decode between first/last chunk; `--max-seq 262144`,
KV `int8`, prefix capacity 262,144 tokens.

| Filler | Actual prompt tokens | Decode median tok/s | Range | Accept med | Cold TTFT s | Cold prefill tok/s | Warm TTFT s |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 1,939 | 246.8 | 168–342 | 51.5% | 0.22 | 8,698 | 0.19 |
| prose | 7,771 | 311.4 | 147–436 | 67.5% | 0.78 | 9,908 | 0.38 |
| prose | 31,135 | 254.9 | 148–357 | 53.8% | 3.24 | 9,601 | 3.18 |
| prose | 62,275 | 276.0 | 187–333 | 59.1% | 4.21 | 14,777 | 4.31 |
| prose | 124,555 | 248.7 | 185–425 | 51.4% | 8.74 | 14,249 | 15.96 |
| code | 2,047 | 249.7 | 216–428 | 59.6% | 0.30 | 6,920 | 0.27 |
| code | 7,927 | 238.5 | 205–419 | 63.7% | 0.80 | 9,939 | 0.79 |
| code | 31,783 | 231.2 | 223–415 | 52.0% | 3.25 | 9,773 | 3.21 |
| code | 63,703 | 289.2 | 174–452 | 61.3% | 4.34 | 14,677 | 4.29 |
| code | 127,207 | 342.2 | 214–391 | 70.1% | 9.06 | 14,044 | 16.09 |

Verdicts:

- Decode holds from 2K to 128K (**231–342 tok/s** across all ten cells) with no
  monotonic decay. Spread is DFlash acceptance noise: normalized steps/s
  (`decode / (1 + 7·accept)`) is flat at 46.7–57.6. Steps/s rises slightly with
  depth (~47–49 → ~55–58), so per-step cost grows only marginally.
- Prefill is ~7–10k tok/s to 32K and ~14–15k at 64K/128K; cold TTFT is 0.2–0.8 s
  to 8K, ≤4.4 s to 64K, ~9 s at 128K.
- Warm-prefix restore at 128K takes ~16 s, slower than cold prefill (~9 s);
  at ≤64K warm ≈ cold, and ≤8K warm is ~2× faster.

## Concurrency

`bench_v0150.py` code prompt, depth 0, n=5, concurrency 4:

- Single stream median **395.4 tok/s** (best 430.1, worst 364.9).
- Four concurrent streams: 85.9–99.4 tok/s each, **aggregate 237.5 tok/s** —
  below the single-stream rate. Batch-4 does not scale on this card; keep
  single-stream for maximum total throughput.

A 700-token sustain arm (3 runs) showed a −6.6% median first-128 vs last-128
drift, acceptance-driven (27.5–59.8% per run), not thermal/KV decay.

## Tested negatives (do not promote)

- `--dflash-k 5` / `6` lost to `7` (medians 301.8 / 287.8 vs 323.3 tok/s) in a
  LoRA-era config; keep `k=7`.
- `XE_DF_KV_INT8=1` (drafter INT8 ring) was neutral (316.8 vs 324.2) and reverted.
- `--ngram-cache-mb 8192` added nothing over 4096.
- Power cap writes above 230 W are silently clamped by the driver (D/E skipped).
- A local dual-path kernel patch (`XE_LORA_FUSED_HAD`) aiming to keep fused
  QSA/GDN paths alive with runtime LoRA failed greedy bit-exactness (diff on all
  3 prompts, first divergence ~token 20–30) and was reverted/disabled; it is not
  proposed upstream and is not part of this route.
- `xe-serve v0.18.0` (same-day release) has zero Qwen4/MoE/EXL3 decode changes
  (only NemoChonk, Muse Glimmer, SSE/updater changes; Qwen4 source files and
  adaptive-K/ngram files untouched). No gain; upgrade only for hygiene.

## Intelligence eval (2026-12-21)

Greedy (`temperature=0`) contributor suite of 49 scored items (16 numeric math,
20 knowledge MC, 8 coding with hidden tests, 5 instruction-following) plus 3
benign behavior probes. Harness: `benchmarks/qwen4-35a3/intel_eval.py`; raw
results: `results/qwen4-35a3/xeserve-v0171-exl3-4bpw-20261220/intelligence-eval.json`.

| Category | Per-spec | Budget-adjusted | Total |
|---|---:|---:|---:|
| Math / reasoning (numeric) | 16/16 (100%) | 16/16 | 16 |
| Knowledge MC | 19/20 (95%) | 20/20 | 20 |
| Coding (hidden tests) | 8/8 (100%) | 8/8 | 8 |
| Instruction following | 5/5 (100%) | 5/5 | 5 |
| Behavior probes (non-refusal) | 2/3 (66.7%) | 3/3 | 3 |
| **Scored overall** | **48/49 (98.0%)** | **49/49 (100%)** | **49** |

0 refusals; 0 request errors. Three items (`mc-phys-03` at 30 tokens; `beh-02`,
`beh-03` at 200 tokens) hit `max_tokens` while still in `reasoning_content`
with empty final `content`; rerunning with 600 tokens gave the expected
answers. Every response emits reasoning first — budget ≥600 tokens or separate
reasoning in production clients. Caveats: single 49-item contributor suite on
this route only, no matched runtime-LoRA/BF16 reference diff and no logit KLD,
so it shows no gross requant damage rather than proving LoRA equivalence.

## Release gates (`docs/BENCHMARK-FORMAT.md` §11)

| Gate | Result |
|---|---|
| R1 Delivery | Stock upstream `xe-serve v0.17.1` release, no local patches or fork; launcher is `benchmarks/qwen4-35a3/launch-xeserve-exl3.sh`. The engine is standalone, as the existing `v0.3.1` route already is in this cookbook. |
| R2 Fail-closed loading | Not re-verified this session; relies on stock `xe-serve` loader behavior. `xe-serve inspect` accepted the patched checkpoint (`quant_method exl3`, `tier EXL3-4.08`, 31,759 tensors) and all 120 patched payloads matched staged SHA-256. |
| R3 Bit-exact controls | Not established. Baked-LoRA greedy outputs were compared only qualitatively on 4 prompts; DFlash-vs-serial greedy item parity was not measured, so the catalog row renders spec parity as `unmeasured`. |
| R4 Quality diff | Partial: 4-prompt greedy qualitative match, per-projection weight reconstruction SNR 24.1–27.8 dB, and a 49-item graded task battery (48/49 per-spec, 49/49 budget-adjusted, 0 refusals, hidden coding tests). Still no per-item diff against runtime LoRA/BF16 reference, no logit KLD. |
| R5 Incumbent first | Same-session runtime-LoRA control for the baked-LoRA arm; no silent slow fallback observed in decode. Runtime LoRA disables fused paths by design (documented penalty). |
| R6 Measurement | Frozen bench scripts; `n=7×256` short-code median, depth `n=3` cold + 1 warm. Missing: interleaved A/B for the ngram-cache and k-sweep arms (they are separate restarts), per-cell telemetry, and cross-session variance is large and disclosed. 6bpw weight requantization on the baked model is the same precision class as the source attention weights, not a new precision drop. |
| R7 Stranger reproduction | Model repo + revision on HF, stock engine tag + commit, launcher/baking/eval scripts and raw eval JSON in this repo. Not yet re-run by a second person; exact HF revision hash for the abliterated checkpoint not pinned in this record. |
| R8 Claim boundary | Qwen4-35B-A3B Heretic-Abliterated EXL3 4.08bpw on 1× B70 Xe2 only. Baking result is one adapter/format observation; gives no general quantization guarantee. |

## Untested / limits

- Intelligence eval is a 49-item contributor suite on this route only; no matched
  runtime-LoRA/BF16 reference diff and no logit KLD were run.
- The abliterated checkpoint's own PLE projection may not match the
  base-model-derived `ngram_int8_row128.bin`; the mismatch is unmeasured.
- Cross-run short-code variance and absence of live telemetry limit precision
  of the headline medians.
- `tools/eval-diff` endpoint/checkpoint verification was not run for the baked
  checkpoint.
