#!/usr/bin/env bash
# Launch Qwen4-35B-A3B INT4 W4A16 (Twu31 LowLatency) on vLLM XPU, one Arc Pro B70.
#
# The overlay folder is mandatory. The checkpoint declares qwen4_moe; the patched
# vLLM only rewrites the MTP draft for qwen4_exp. Without the overlay the draft
# falls back to Transformers and OOMs trying to put 38.15 GiB on the GPU.
#
#   bash benchmarks/qwen4-35a3/launch-qwen4-mtp2.sh /path/to/models 153600 8000
#   MODE=no-spec bash ...                      # baseline, no speculation
#   MODE=mtp1|mtp2|mtp3 bash ...               # speculation depth
#   CACHE=off bash ...                         # disable prefix caching
#   KEYFILE=~/.config/qwen4/api_key bash ...   # enable Bearer auth
#
# The image is built locally, not pulled. See docs/qwen4-35a3/QWEN4-MOE-VLLM-XPU.md.
set -euo pipefail

MODEL_ROOT=${1:?usage: $0 MODEL_ROOT [CTX] [PORT]}
CTX=${2:-153600}
PORT=${3:-8000}
MODE=${MODE:-mtp2}
UTIL=${UTIL:-0.93}
SEQ=${SEQ:-2}
BATCHED=${BATCHED:-8192}
CACHE=${CACHE:-on}
TOOLS=${TOOLS:-1}
IMAGE=${IMAGE:-qwen4-vllm:7c02656e8b}
CONTAINER=${CONTAINER:-qwen4-mtp}
KEYFILE=${KEYFILE:-$HOME/.config/qwen4/api_key}
OVERLAY="$MODEL_ROOT/Qwen4-35B-A3B-INT4-W4A16-exp"
SPEC="/tmp/${CONTAINER}-spec.json"

if [ ! -f "$OVERLAY/config.json" ]; then
  echo "Missing overlay config: $OVERLAY/config.json" >&2
  echo "Create it with the three renamed keys; see the recipe." >&2
  exit 1
fi
if [ ! -L "$OVERLAY/tokenizer-compat" ] && [ ! -d "$OVERLAY/tokenizer-compat" ]; then
  echo "Missing $OVERLAY/tokenizer-compat (the checkpoint ships it)." >&2
  exit 1
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Image $IMAGE not found. Build it first:" >&2
  echo "  docker build -t $IMAGE .   # Dockerfile in the recipe" >&2
  exit 1
fi
if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  echo "Container $CONTAINER is already running." >&2
  exit 1
fi

case "$MODE" in
  no-spec)
    printf '%s\n' '{}' > "$SPEC"
    SPEC_ARGS=()
    ;;
  mtp1|mtp2|mtp3)
    N=${MODE#mtp}
    printf '{"method":"mtp","num_speculative_tokens":%s}\n' "$N" > "$SPEC"
    SPEC_ARGS=(--speculative-config "$(cat "$SPEC")")
    ;;
  *)
    echo "MODE must be no-spec, mtp1, mtp2, or mtp3." >&2
    exit 2
    ;;
esac

case "$CACHE" in
  on) CACHE_ARG=--enable-prefix-caching ;;
  off) CACHE_ARG=--no-enable-prefix-caching ;;
  *) echo "CACHE must be on or off." >&2; exit 2 ;;
esac

TOOL_ARGS=()
if [ "$TOOLS" = "1" ]; then
  TOOL_ARGS=(--enable-auto-tool-choice --tool-call-parser qwen3_xml)
fi

AUTH_ARGS=()
if [ -s "$KEYFILE" ]; then
  AUTH_ARGS=(--api-key "$(tr -d '\r\n' < "$KEYFILE")")
  echo "API key auth: enabled ($KEYFILE)"
else
  echo "API key auth: disabled"
fi

echo "Starting $CONTAINER from $MODEL_ROOT on 0.0.0.0:${PORT} (mode=${MODE}, ctx=${CTX}, util=${UTIL})"

exec docker run --rm --name "$CONTAINER" \
  -p "0.0.0.0:${PORT}:8000" \
  --device /dev/dri:/dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  --ipc=host \
  --shm-size 16g \
  -v "$MODEL_ROOT:/models:ro" \
  -e VLLM_TARGET_DEVICE=xpu \
  -e ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE \
  -e ZE_AFFINITY_MASK=0 \
  -e VLLM_XPU_ENABLE_XPU_GRAPH=1 \
  -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  --entrypoint vllm \
  "$IMAGE" serve /models/Qwen4-35B-A3B-INT4-W4A16-exp \
    --model-impl vllm \
    --trust-remote-code \
    --quantization compressed-tensors \
    --language-model-only \
    --chat-template /models/Qwen4-35B-A3B-INT4-W4A16-exp/tokenizer-compat/chat_template.jinja \
    --served-model-name qwen4 \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len "$CTX" \
    --gpu-memory-utilization "$UTIL" \
    --max-num-seqs "$SEQ" \
    --max-num-batched-tokens "$BATCHED" \
    --reasoning-parser qwen3 \
    "${TOOL_ARGS[@]}" \
    "${AUTH_ARGS[@]}" \
    "$CACHE_ARG" \
    "${SPEC_ARGS[@]}"
