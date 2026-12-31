# Qwen4-35B-A3B & `xe-serve v0.19.0` on Intel Arc Pro B70

This directory is the hub for `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`) and the standalone C++20 / Intel Level Zero inference engine **[`SergiioB/xe-serve`](https://github.com/SergiioB/xe-serve)** on `1×` and `2× Intel Arc Pro B70` (`32 GB`, `bmg_g31`, `608 GB/s`).

**Current release:** [`xe-serve v0.19.0`](https://github.com/SergiioB/xe-serve/releases/tag/v0.19.0) (`95f4211944ab82eed246e0dc2c387ca5b0983136`, published `2026-12-22`), shipping a mandatory `47`-module (`38` required + `9` optional), `141`-file, `1,281`-kernel `0 B`-spill AOT pack (`0/47` Float64 `.spv`, SHA-256 `b2ced98dc736582aec7a0e07528d64bea842a2da56b3eec087e724fb8ff6af39`) and non-root Docker image `ghcr.io/sergiiob/xe-serve:v0.19.0` (pinned Intel Compute Runtime `26.44.40734.8` + Level Zero `1.37.0`, `+0.95 GiB` usable VRAM on `32 GB` B70 cards).

## Choose a route

| Route | Hardware | Artifact and serving goal | Start here |
|---|---|---|---|
| **Current (`v0.19.0`, `2026-12-22`):** `xe-serve v0.19.0` + `Qwen4-35B-A3B` EXL3 `4.17` (`1207` MTP-K2 / zero-copy prefix / `--kv-resident`) | One B70 | Real model-card sampling (`T=1.0, top_p=0.95, top_k=20`, `n=3` median): **`133.74 tok/s`** serial (`+2.90%` vs `129.98`), **`189.47 tok/s`** MTP-K2 (`+1.75%` vs `186.21`, `ndiff = 0`). Opt-in `XE_KV_ZEROCOPY_PREFIX=1` drops `C=8` live KV `1.89 -> 0.20 GiB` (`-89.4%`); `--kv-resident` streams INT8 KV from host RAM (`9.08 -> 0.05 GiB` KV VRAM on `15.1K` prompt at `111.4 tok/s`, `ndiff = 0`). | [v0.19.0 evidence receipt](../../results/qwen4-35a3/xeserve-v019-20261222/README.md), [`xe-serve v0.19.0`](https://github.com/SergiioB/xe-serve/releases/tag/v0.19.0) |
| **Current (`v0.19.0`, `2026-12-22`):** `xe-serve v0.19.0` cross-family highlights (`11` families, incl. Day-0 `LFM3-1.7B`) | One or two B70s | Real sampling (`T > 0`): **Qwen3.8-180B EXL3 2.50** (`1× B70` + `16 GB` RAM, 3-tier Union) **`70.53`** plain / **`87.06`** MTP-K3 / **`2,534.6`** `5.4K` prefill (`2.18×`/`2.21×`/`5.45×`); **Cascade-3 30B** **`16,381`** `4K` prefill / **`361.07`** `C=8`; **Muse 1.5 30B EXL3** **`66.36`** DFlash-2 / **`344.65`** `C=16`; **NemoChonk Nano 95B** (`2× B70 --tp 2`) **`6,681`** `4K` / **`127.39`** MTP-K2 / **`115.83`** serial (EXL3) & **`244.75`** `C=16` (MXFP4); **LFM3-1.7B + DFlash-2** **`20,429.9`** `4K` / **`182.16 tok/s`** (`4.14 GiB`); **Gemma-4 12B** `32K` DFlash **`63.76 tok/s`**. | [v0.19.0 evidence receipt](../../results/qwen4-35a3/xeserve-v019-20261222/README.md) |
| **Historical (`v0.3.1`, `2026-12-04`):** `xe-serve v0.3.1` + `XeBit4` (`GPTQ-G16`, `HadAutoNoPerm`, `--mtp-k 1`) | One B70 (230 W) | [`SergiioB/Qwen4-35B-A3B-XeBit4`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4) (`20.08 GiB` safetensors, `~18.1 GiB` VRAM; WT2 PPL `7.3060` vs BF16 `7.3107`). Official normal sampling (`T=1.0, top_p=0.95, top_k=20`): **`143.1 tok/s`** serial (`K=0`), **`186.1 tok/s`** MTP-1 (`K=1`), **`79,789`-tok 3-code NIAH `3/3`** at **`4,576.2 tok/s`** prefill / **`162.3 tok/s`** decode. Works on 8–16 GB RAM hosts via `--ngram-residency auto` (`~4.15 GiB` RSS). | Catalog record `qwen4-35a3-xeserve-v031-xebit4-1xb70-20261204`, [`xe-serve v0.3.1`](https://github.com/SergiioB/xe-serve/releases/tag/v0.3.1) |
| **Historical (`v0.3.1`, `2026-12-04`):** `xe-serve v0.3.1 --tp 2` + `XeBit4` (`--mtp-k 1`) | Two B70s (230 W each) | Same [`SergiioB/Qwen4-35B-A3B-XeBit4`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4) (`~9.9–10.4 GiB/GPU`). Official normal sampling (`T=1.0, top_p=0.95, top_k=20`): **`172.9 tok/s`** serial (`K=0`), **`236.8 tok/s`** MTP-1 (`K=1`; `241.9–246.6 tok/s` sustained in live game generation), **`6,578 tok/s`** 16K prefill (`T1` sequence-parallel HC). | Catalog record `qwen4-35a3-xeserve-v031-xebit4-2xb70-tp2-20261204`, [`xe-serve v0.3.1`](https://github.com/SergiioB/xe-serve/releases/tag/v0.3.1) |
| **Historical (`v0.15.0`, `2026-12-15`):** `xe-serve v0.15.0` + `Qwen4-35B-A3B` EXL3 `4.17` + Glimpse v1 drafter (`--dflash-k 7`), agentic 262K route | One B70 (230 W) | Single-stream decode (salted cold prompts, `T=1.0, top_p=0.95, top_k=20`, n=5): **prose `161.3`, code `354.0` median (best `437.9`), math `205.5` tok/s**; conc-4 aggregate `248.4`. Traffic-weighted headline `+20.1%` single-stream / `+39%` per-stream at 6-way vs default flags ([xe-serve PR #158](https://github.com/SergiioB/xe-serve/pull/158)). Speed-only claim; `spec_parity` unmeasured. | [v0.15.0 evidence receipt](../../results/qwen4-35a3/xeserve-v0150-glimpse-20261215/README.md) |
| Smaller-VRAM tiers (`XeBit3.6m`, `XeBit3`) + optional half-size PLE table (`LM4`) | One or two B70s (or `24 GB` Arc cards) | [`XeBit3.6m`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3.6m) (`17.49 GiB`, WT2 PPL `7.3968`), [`XeBit3`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit3) (`16.24 GiB`, WT2 PPL `7.4219`), and optional 4-bit Lloyd-Max PLE table [`SergiioB/Qwen4-35B-A3B-PLE-Table`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE-Table) (`9.54 GiB` vs `19.37 GiB` INT8, `20.09 dB` SNR). | [HF PLE Table](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE-Table) |

## Quick start (`xe-serve v0.19.0`)

```bash
# Option A: Docker (pinned Intel Compute Runtime 26.44.40734.8 + Level Zero 1.37.0, non-root xe user)
docker pull ghcr.io/sergiiob/xe-serve:v0.19.0
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
  --ulimit memlock=-1:-1 -p 8000:8000 -v ~/models:/models:ro \
  ghcr.io/sergiiob/xe-serve:v0.19.0 serve \
  --model /models/Qwen4-35B-A3B-exl3-4.17 --host 0.0.0.0 --port 8000

# Option B: Native Linux (install or upgrade, pulls the verified v0.19.0 141-file 0-spill kernel pack)
git clone https://github.com/SergiioB/xe-serve.git && cd xe-serve
./install.sh --install-bin
# Existing installs:
xe-serve update
# or: git pull --ff-only && ./install.sh --install-bin

# Auto-detect Arc GPUs + RAM and serve
xe-serve run --model ~/models/Qwen4-35B-A3B-exl3-4.17
```

## Measured shape to quote (`2026-12-22`, `xe-serve v0.19.0`)

| Field | Value |
|---|---|
| Engine | [`SergiioB/xe-serve@v0.19.0`](https://github.com/SergiioB/xe-serve/releases/tag/v0.19.0) (`95f4211944ab82eed246e0dc2c387ca5b0983136`), `47`-module (`38` req + `9` opt), `141`-file, `1,281`-kernel `0 B`-spill pack (`0/47` Float64 `.spv`, SHA-256 `b2ced98dc736582aec7a0e07528d64bea842a2da56b3eec087e724fb8ff6af39`) |
| Docker | `ghcr.io/sergiiob/xe-serve:v0.19.0` (Compute Runtime `26.44.40734.8`, Level Zero `1.37.0`, non-root `xe`, `+0.95 GiB` usable VRAM on `32 GB` B70) |
| Sampling | Real model-card sampling (`T > 0`, `n=3` medians). Greedy (`T=0`) used strictly for `ndiff = 0` parity (`drafted > 0`). |
| `1× B70` Qwen4-35B-A3B EXL3 `4.17` | **`133.74 tok/s`** serial (`+2.90%`), **`189.47 tok/s`** `1207` MTP-K2 (`+1.75%`, `ndiff = 0`); `XE_KV_ZEROCOPY_PREFIX=1` drops `C=8` live KV `1.89 -> 0.20 GiB` (`-89.4%`); `--kv-resident` drops `15.1K` KV VRAM `9.08 -> 0.05 GiB` (`111.4 tok/s`, `ndiff = 0`) |
| `1× B70` + `16 GB` RAM Qwen3.8-180B EXL3 `2.50` | 3-tier Union offload (`#400`): **`70.53 tok/s`** plain (`2.18×`), **`87.06 tok/s`** MTP-K3 (`2.21×`), **`2,534.6 tok/s`** `5.4K` prefill (`5.45×`, up to `11.90×` short). `VRAM-cap sim on B70` (`35B` at `11.2 GiB`): `1.16×–1.48×` decode / `2.20×–6.85×` prefill (`ndiff = 0`). |
| Other `1×` / `2× B70` `v0.19.0` receipts | **Cascade-3 30B** `16,381` `4K` / `14,121` `16K` / `361.07` `C=8` (`8/8` exact); **Muse 1.5 30B EXL3** `66.36` DFlash-2 (`1.89×`, `ndiff = 0`) / `344.65` `C=16` (`XE_MUSE_KV_ZEROCOPY=1` `-35.5%` KV, `-42.5%` TTFT); **NemoChonk Nano 95B** (`2× B70 --tp 2`) EXL3 `6,681` `4K` / `127.39` MTP-K2 / `115.83` serial & `1× B70` `--dflash2` `101.08`, MXFP4 `244.75` `C=16` / `107.51` serial; Day-0 **LFM3-1.7B + DFlash-2** `20,429.9` `4K` / `182.16` (`4.14 GiB`, `ndiff = 0`); **Gemma-4 12B** `32K` DFlash `63.76` (`+13.4%`). |

## Historical shape (`2026-12-04`, `xe-serve v0.3.1`)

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

## Stability hardening shipped in `v0.3.1`

- **Full-vocab top-K sampling (`DNR-057`):** Fixed `topk_f32_stage1` hardcoded `nwg=32` (`98,304` max index) that silently dropped `</think>` (`248,069`) and `<|im_end|>` (`248,046`) under normal sampling (`T > 0`) and `TP=2`, eliminating infinite reasoning loops.
- **Per-slot recorded Level Zero graphs:** Indexed `graph_m1_`, `graph_verify_`, and `graph_commit_` per slot (`[8]`) so concurrent `--max-concurrent >= 2` slots never replay another slot's KV/GDN pointers.
- **TP=2 fail-closed barrier & 2-phase graph recording:** Moved `d_tp_err_` to zero-copy host USM checked after every sync, added 2-phase record-then-submit across ranks, and bounded the TP prefill graph cache.
- **HTTP/SSE & OpenAI parity:** Decoupled per-job SSE queues (slow clients cannot stall GPU scheduling), `POLLRDHUP` client disconnect cancellation, OpenAI-standard `max_tokens` default, `ReasoningSplitter` before `StopStringFilter`, `reasoning_effort` control, and fail-closed HTTP 400 on unsupported `tools`.

## Do not mix

- `xe-serve v0.19.0` (`EXL3 4.17`) rates with historical `xe-serve v0.3.1` (`XeBit4`) or `v0.1.0` day-0 rates.
- Official normal-sampling rates (`T > 0`) with greedy exactness probes (`T = 0`).
- `1× B70` rates with `2× B70 --tp 2` rates, `C=8`/`C=16` aggregate batch rates, or `VRAM-cap sim on B70` runs.
- Sub-4-bit PLE compression ideas (`DNR-055`) with the shipped `INT8` (`19.37 GiB`) or `LM4` (`9.54 GiB`, `20.09 dB`) tables.
