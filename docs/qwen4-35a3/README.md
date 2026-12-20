# Qwen4-35B-A3B on Intel Arc Pro B70 (`xe-serve`)

This directory is the family hub for `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`) on `1×` and `2× Intel Arc Pro B70` (32 GB, `bmg_g31`, 230 W) using the standalone C++20 / Intel Level Zero inference engine **[`SergiioB/xe-serve`](https://github.com/SergiioB/xe-serve)**. Two engine/quantization generations are documented: the `v0.3.1` `XeBit4` route and the `v0.17.1` EXL3 4.0bpw + DFlash-2 route.

## Choose a route

| Route | Hardware | Artifact and serving goal | Start here |
|---|---|---|---|
| **Current (`v0.17.1`, `2026-12-20`):** `xe-serve v0.17.1` + Heretic-Abliterated EXL3 4.0bpw + baked pi-LoRA + Glimpse DFlash-2 `k=7` | One B70 (230 W) | [`catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw`](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw) (`4.08bpw` average, `6bpw` attention, `17.27 GiB` weights) + base-derived `ngram_int8_row128.bin` (`--ngram-residency nvme`, **`XE_NGRAM_CACHE_MB=4096`**). Short-code median **`359.7 tok/s`** baked-LoRA (best `437.9`, same-session runtime-LoRA ref `251.4`; later session `395.4`) with model-card sampling (`T=1.0, top_p=0.95, top_k=20`), KV `int8`; decode **`231–342 tok/s`** from 2K to 128K depth; prefill **`~7–15k tok/s`**, cold TTFT `0.2→9 s`. Runtime `--lora` costs ~16% median (disables fused QSA/GDN paths); offline baking into the EXL3 payloads recovers speed but is a fresh 6bpw requantization (see caveat). | Catalog record `qwen4-35a3-xeserve-v0171-exl3-4bpw-1xb70-20261220`, [recipe](XESERVE-EXL3-4BPW.md), [receipt](../../results/qwen4-35a3/xeserve-v0171-exl3-4bpw-20261220/README.md) |
| **`v0.3.1` route (`2026-12-04`):** `xe-serve v0.3.1` + `XeBit4` (`GPTQ-G16`, `HadAutoNoPerm`, `--mtp-k 1`) | One B70 (230 W) | [`SergiioB/Qwen4-35B-A3B-XeBit4`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4) (`20.08 GiB` safetensors, `~18.1 GiB` VRAM; WT2 PPL `7.3060` vs BF16 `7.3107`). Official normal sampling (`T=1.0, top_p=0.95, top_k=20`): **`143.1 tok/s`** serial (`K=0`), **`186.1 tok/s`** MTP-1 (`K=1`), **`79,789`-tok 3-code NIAH `3/3`** at **`4,576.2 tok/s`** prefill / **`162.3 tok/s`** decode. Works on 8–16 GB RAM hosts via `--ngram-residency auto` (`~4.15 GiB` RSS). | Catalog record `qwen4-35a3-xeserve-v031-xebit4-1xb70-20261204`, [`xe-serve v0.3.1`](https://github.com/SergiioB/xe-serve/releases/tag/v0.3.1) |
| **`v0.3.1` route (`2026-12-04`):** `xe-serve v0.3.1 --tp 2` + `XeBit4` (`--mtp-k 1`) | Two B70s (230 W each) | Same [`SergiioB/Qwen4-35B-A3B-XeBit4`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4) (`~9.9–10.4 GiB/GPU`). Official normal sampling (`T=1.0, top_p=0.95, top_k=20`): **`172.9 tok/s`** serial (`K=0`), **`236.8 tok/s`** MTP-1 (`K=1`; `241.9–246.6 tok/s` sustained in live game generation), **`6,578 tok/s`** 16K prefill (`T1` sequence-parallel HC). | Catalog record `qwen4-35a3-xeserve-v031-xebit4-2xb70-tp2-20261204`, [`xe-serve v0.3.1`](https://github.com/SergiioB/xe-serve/releases/tag/v0.3.1) |
| Smaller-VRAM tiers (`XeBit3.6m`, `XeBit3`) + optional half-size PLE table (`LM4`) | One or two B70s (or `24 GB` Arc cards) | [`XeBit3.6m`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3.6m) (`17.49 GiB`, WT2 PPL `7.3968`), [`XeBit3`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3) (`16.24 GiB`, WT2 PPL `7.4219`), and optional 4-bit Lloyd-Max PLE table [`SergiioB/Qwen4-35B-A3B-PLE-Table`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE-Table) (`9.54 GiB` vs `19.37 GiB` INT8, `20.09 dB` SNR). | [HF PLE Table](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE-Table) |

## Measured shape to quote (`2026-12-04`, `xe-serve v0.3.1`)

| Field | Value |
|---|---|
| Base model | `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920` |
| Published artifact | [`SergiioB/Qwen4-35B-A3B-XeBit4`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4) (`20.08 GiB` safetensors, `1,702` tensors hashed in `tensor_sha256_manifest.json`) + `19.37 GiB` `ngram_int8_row128.bin` (or optional `9.54 GiB` [`ngram_lm4_row128.bin`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE-Table)) |
| Engine | [`SergiioB/xe-serve@v0.3.1`](https://github.com/SergiioB/xe-serve/releases/tag/v0.3.1) (`c39b59e46ad609b0f6b6abf2098d22cf4ec77362`), standalone C++20 / Level Zero, 13/13 kernel packs 0-spill on `bmg_g21` and `bmg_g31` across `ocloc 26.05` (`IGC 2.28.4`) and `ocloc 26.44` (`IGC 2.43.9`) |
| Architecture | 40 layers (30 Gated DeltaNet + 10 QSA Sparse Attention, `head_dim=256`, `kv_heads=2`, `q_heads=16`), 256 experts top-8 (`moe_intermediate=512`), 4-stream Hyper-Connections, Layer-1 PLE n-gram table, native 1-layer MTP head, `vocab_size=248,320` |
| Sampling | Official normal sampling (`T=1.0, top_p=0.95, top_k=20`), `--prefill-chunk 2048`, 230 W cap |
| `1× B70` decode & 80K NIAH | **`143.1 tok/s`** (`K=0`), **`186.1 tok/s`** (`K=1`); `79,789`-tok 3-code NIAH **`3/3`** at **`4,576.2 tok/s`** prefill / **`162.3 tok/s`** decode (`26.05` AOT) and `4,465.9` / `165.1 tok/s` (`26.44` `--force-spirv`); sustained 4,415-tok HTML5 game generation `190.6 tok/s` |
| `2× B70 (--tp 2)` decode & 16K prefill | **`172.9 tok/s`** (`K=0`), **`236.8 tok/s`** (`K=1`); 16K prefill **`6,578 tok/s`** (`T1` sequence-parallel HC, bit-exact); sustained CLI game generation `241.9–246.6 tok/s` |
| 40-layer held-out quality vs BF16 | `XeBit4`: WT2 PPL `7.3060` (BF16 `7.3107`), WT2 KL `0.0708`, Top-1 `88.65%`; Code PPL `2.2096` (BF16 `2.1167`), Code KL `0.1375`, Top-1 `91.54%` |
| Determinism & static gates | 3× fresh-boot greedy determinism `3/3` identical on both `26.05` AOT and `26.44` `--force-spirv`; `tests/audit_static.py` 5/5 gates pass (0 macro self-shadowing, 285/285 OpenCL↔C++ kernel ABI checks, 0 `-Wall -Wextra -Wuninitialized` warnings) |

## Quick start (`xe-serve v0.3.1`, `XeBit4` route)

```bash
# 1. Clone and build xe-serve v0.3.1 (downloads verified kernel pack automatically)
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh

# 2. Download XeBit4 checkpoint
hf download SergiioB/Qwen4-35B-A3B-XeBit4 --local-dir ./models/qwen4-35b-a3b-xebit4

# 2b. (Optional) Half-size 9.54 GiB 4-bit Lloyd-Max PLE table (saves 9.83 GiB disk & RAM)
# hf download SergiioB/Qwen4-35B-A3B-PLE-Table --local-dir ./models/qwen4-ple-lm4

# 3a. Single-GPU CLI chat with MTP-1
./build/xe-serve --model ./models/qwen4-35b-a3b-xebit4 --mtp-k 1 \
  --chat "Write a lock-free ring buffer in C++20."

# 3b. Dual-GPU (--tp 2) OpenAI-compatible HTTP/SSE server
./build/xe-serve --serve \
  --model ./models/qwen4-35b-a3b-xebit4 \
  --tp 2 \
  --mtp-k 1 \
  --max-concurrent 8 \
  --max-seq 8192 \
  --port 8080
```

On hosts with **8–16 GB RAM**, `--ngram-residency auto` (default in `v0.3.1`) automatically streams the PLE table over `O_DIRECT` NVMe with a bounded row cache (`~4.15 GiB` total host RSS).

## Stability hardening shipped in `v0.3.1`

- **Full-vocab top-K sampling (`DNR-057`):** Fixed `topk_f32_stage1` hardcoded `nwg=32` (`98,304` max index) that silently dropped `</think>` (`248,069`) and `<|im_end|>` (`248,046`) under normal sampling (`T > 0`) and `TP=2`, eliminating infinite reasoning loops.
- **Per-slot recorded Level Zero graphs:** Indexed `graph_m1_`, `graph_verify_`, and `graph_commit_` per slot (`[8]`) so concurrent `--max-concurrent >= 2` slots never replay another slot's KV/GDN pointers.
- **TP=2 fail-closed barrier & 2-phase graph recording:** Moved `d_tp_err_` to zero-copy host USM checked after every sync, added 2-phase record-then-submit across ranks, and bounded the TP prefill graph cache.
- **HTTP/SSE & OpenAI parity:** Decoupled per-job SSE queues (slow clients cannot stall GPU scheduling), `POLLRDHUP` client disconnect cancellation, OpenAI-standard `max_tokens` default, `ReasoningSplitter` before `StopStringFilter`, `reasoning_effort` control, and fail-closed HTTP 400 on unsupported `tools`.

## v0.17.1 EXL3 route (2026-12-20)

Exact pins, launch flags, the runtime-vs-baked LoRA tradeoff, the baking
quantization caveat, the full 2K–128K depth table, concurrency, tested
negatives, and release-gate results live in
[`XESERVE-EXL3-4BPW.md`](XESERVE-EXL3-4BPW.md). The launch helper is
[`benchmarks/qwen4-35a3/launch-xeserve-exl3.sh`](../../benchmarks/qwen4-35a3/launch-xeserve-exl3.sh).

## Do not mix

- `xe-serve v0.17.1` EXL3 4.0bpw / DFlash-2 `k=7` / KV `int8` rates with `xe-serve v0.3.1` XeBit4 / native MTP-1 rates, or with base-model `qwen4-exl3-4.17` numbers.
- Runtime `--lora` rates with baked-LoRA (no `--lora`) rates; the runtime LoRA disables fused QSA/GDN fast paths.
- Baked-LoRA outputs with runtime-LoRA outputs as exact parity: the adapter delta (0.07–0.16% RMS) is far below one 6bpw EXL3 requantization pass (~4–5% RMS).
- `xe-serve v0.3.1` (`Wave 4`) rates with `v0.1.0` day-0 snapshot rates.
- Official normal-sampling rates (`T=1.0, top_p=0.95, top_k=20`) with greedy exactness probes (`T=0`).
- `1× B70` rates (`143.1` / `186.1 tok/s`) with `2× B70 --tp 2` rates (`172.9` / `236.8 tok/s`) or `C=8` aggregate batch rates.
- Sub-4-bit PLE compression ideas (`DNR-055`) with the shipped `INT8` (`19.37 GiB`) or `LM4` (`9.54 GiB`, `20.09 dB`) tables.
