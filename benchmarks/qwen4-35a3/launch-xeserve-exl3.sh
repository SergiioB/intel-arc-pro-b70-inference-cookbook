#!/usr/bin/env bash
# Launch the Qwen4-35B-A3B Heretic-Abliterated EXL3 4.0bpw route on one B70.
# Engine: stock xe-serve v0.17.1 (a22781f21b5a1226cb40433d5a11902b2df52705).
# Usage:
#   MODEL=/path/to/model NGRAM_TABLE=/path/to/ngram_int8_row128.bin \
#   DFLASH=/path/to/Qwen4-35B-A3B-Dflash2 \
#   benchmarks/qwen4-35a3/launch-xeserve-exl3.sh
# Optional env:
#   XE_SERVE=${XE_SERVE:-xe-serve}          # binary on PATH or absolute path
#   XE_SERVE_NGRAM_CACHE_MB=4096            # PLE NVMe row cache; 256 is the default
#   XE_SERVE_HOST=127.0.0.1 XE_SERVE_PORT=8000
# Set --lora only if not using weights baked with docs/qwen4-35a3/bake_exl3_lora.py.
# Runtime LoRA disables fused QSA/GDN fast paths (~16% slower median).
set -euo pipefail

: "${MODEL:?set MODEL to the EXL3 model directory}"
: "${NGRAM_TABLE:?set NGRAM_TABLE to ngram_int8_row128.bin}"
: "${DFLASH:?set DFLASH to the Glimpse Qwen4-35B-A3B DFlash-2 drafter directory}"

export XE_GDN_SSTATE="${XE_GDN_SSTATE:-bf16}"
export XE_GDN_FUSED_M8="${XE_GDN_FUSED_M8:-1}"
export XE_NGRAM_CACHE_MB="${XE_SERVE_NGRAM_CACHE_MB:-4096}"

exec "${XE_SERVE:-xe-serve}" serve \
  --model "$MODEL" \
  --ngram-table "$NGRAM_TABLE" \
  --ngram-residency nvme \
  --dflash "$DFLASH" \
  --dflash-k 7 \
  --kv-quant int8 \
  --max-concurrent 4 \
  --max-seq 262144 \
  --prefill-chunk 4096 \
  --prefill-layer-slice 2 \
  --temp 1.0 --top-p 0.95 --top-k 20 \
  --host "${XE_SERVE_HOST:-127.0.0.1}" \
  --port "${XE_SERVE_PORT:-8000}"
