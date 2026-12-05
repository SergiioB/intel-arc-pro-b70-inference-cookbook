# Qwen4-35B-A3B INT4 W4A16 on Intel Arc Pro B70 (vLLM XPU, MTP2)

Single B70, TP1, 153,600-token context, speculative decoding at MTP depth 2. This route
exists because upstream vLLM did not support Qwen4 on Intel GPUs when we wrote it. The
recipe therefore builds a derived image from a pinned pull-request commit.

**Claim boundary.** The decode and prefill numbers below come from one session on one card.
They are not an n=5 campaign, they were not run through the cookbook's phase-separated
harness, and they do not enter the public n=5 catalog. The catalog record for this family
is a `capability` record. Treat the numbers as a first look.

## Stack (do not substitute)

| Component | Exact tested value |
|---|---|
| Base image | `vllm/vllm-openai-xpu@sha256:2388b13639e10c7f0d754f79cebedabd2d9b36a788373fdba761bda0976a3ac3` |
| vLLM in the base image | `0.35.0rc1.dev208+g9bf392079` |
| transformers | commit `dab8c6c8b156ba65ec42a8f31ec7e64ff31d9a39` (`5.26.0.dev0`) |
| Qwen4 XPU code | [`afierka-intel/vllm` commit `7c02656e8b`](https://github.com/afierka-intel/vllm/commit/7c02656e8b9081e13695b357fec3f7a8a05dfbed), saved as [`patches/qwen4-exp-7c02656e8b.patch`](../../patches/qwen4-exp-7c02656e8b.patch) |
| Model | `Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency`, revision `5adb0e01e6f878e138f7fed72e864ba0e74b0733` |
| Quantization | W4A16 GPTQ (routed + shared experts, GDN, QSA) with the FP8 n-gram table |
| Context / util / seqs | 153,600 / 0.93 / 2 |
| Batched tokens | 8,192 |
| KV cache dtype | `auto` (BF16) |
| Cache | prefix caching on (vLLM default) |
| Speculation | MTP, depth 2 |
| Tool calls | `qwen3_xml` parser |
| Reasoning | `qwen3` parser |

This is **not** the Qwen3.8 `f01e24f6` digest, and it is not the Qwen3.6 Pi digest. Do not
mix patch lists or numbers across families.

## Why the extra config folder

The checkpoint declares the newer config family:

```json
"model_type": "qwen4_moe",
"architectures": ["Qwen4MoeForConditionalGeneration"],
"text_config": {"model_type": "qwen4_moe_text", ...}
```

The patched vLLM rewrites a draft model to the native `Qwen4ExpMTP` class only when the
config says `qwen4_exp` or `qwen4_exp_text`. With `qwen4_moe`, the draft keeps
`Qwen4MoeForConditionalGeneration`, which has no vLLM implementation. vLLM then loads the
draft through the Transformers backend, and that backend allocates the full n-gram table as
bf16 on the GPU:

```text
torch.OutOfMemoryError: XPU out of memory. Tried to allocate 38.15 GiB.
```

Engram options do not help. `cpu_offload` is already the default and applies to vLLM's own
PLE embedding, `disk_offload` is rejected on XPU by the config validator, and draft
`hf_overrides` forward only rope keys.

The workaround is a sibling folder with one renamed `config.json` and symlinks to the real
checkpoint. It changes three keys and nothing else.

## Quick start

The launcher assumes the image tag `qwen4-vllm:7c02656e8b` and this layout:

```text
$MODEL_ROOT/
  Qwen4-35B-A3B-INT4-W4A16/       downloaded checkpoint
  Qwen4-35B-A3B-INT4-W4A16-exp/   overlay folder
```

```bash
# 1. Build the image (see "Build the image" below for the Dockerfile)
cd ~/qwen4/build && docker build -t qwen4-vllm:7c02656e8b .

# 2. Download + prepare the overlay (see Step 2 below)

# 3. Launch
bash benchmarks/qwen4-35a3/launch-qwen4-mtp2.sh "$HOME/qwen4/models" 153600 8000
```

The first start takes about three minutes. Wait for `Application startup complete.` and
check for both architecture lines:

```text
Resolved architecture: Qwen4ExpForConditionalGeneration
Resolved architecture: Qwen4ExpMTP
```

If the second line names `TransformersMultiModalMoEForConditionalGeneration`, the overlay
is wrong or the mount path is wrong. Stop and fix it before testing.

## Step 1: check the hardware

```bash
lspci | grep -i "vga\|display"
ls -l /dev/dri
free -g
```

You need one Arc GPU with 32 GB, at least 60 GB of system RAM, and the `xe` driver. On a
two-GPU machine, `renderD128` is usually the CPU's built-in graphics and `renderD129` is the
Arc card.

## Step 2: download the model and build the overlay

```bash
pip install -U huggingface_hub
mkdir -p ~/qwen4/models
hf download Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency \
  --revision 5adb0e01e6f878e138f7fed72e864ba0e74b0733 \
  --local-dir ~/qwen4/models/Qwen4-35B-A3B-INT4-W4A16

cd ~/qwen4/models
mkdir -p Qwen4-35B-A3B-INT4-W4A16-exp
cd Qwen4-35B-A3B-INT4-W4A16-exp
ln -s ../Qwen4-35B-A3B-INT4-W4A16/* .
rm config.json

python3 - <<'PY'
import json

cfg = json.load(open("../Qwen4-35B-A3B-INT4-W4A16/config.json"))
cfg["model_type"] = "qwen4_exp"
cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
cfg["text_config"]["model_type"] = "qwen4_exp_text"
json.dump(cfg, open("config.json", "w"), indent=2)
PY
```

`config.json` must be a real file. Everything else in that folder is a relative symlink, so
the launcher mounts the **parent** directory and not the overlay folder alone.

The checkpoint ships its own chat template at `tokenizer-compat/chat_template.jinja`.

## Step 3: build the image

The patch in this repo is already filtered to `vllm/models/qwen4_exp/`, so it applies with
`patch -p1` inside `/vllm-workspace` and does not touch tests, docs, or CI files.

```dockerfile
FROM vllm/vllm-openai-xpu@sha256:2388b13639e10c7f0d754f79cebedabd2d9b36a788373fdba761bda0976a3ac3

RUN pip install --no-deps --no-cache-dir \
    "git+https://github.com/huggingface/transformers.git@dab8c6c8b156ba65ec42a8f31ec7e64ff31d9a39"

COPY qwen4-exp-7c02656e8b.patch /tmp/qwen4_exp.patch

RUN cd /vllm-workspace && patch -p1 --batch --forward < /tmp/qwen4_exp.patch && \
    rm -rf /opt/venv/lib/python3.14/site-packages/vllm/models/qwen4_exp && \
    cp -r /vllm-workspace/vllm/models/qwen4_exp \
          /opt/venv/lib/python3.14/site-packages/vllm/models/qwen4_exp && \
    for SP in /opt/venv/lib/python3.14/site-packages/vllm/models/qwen4_exp \
              /vllm-workspace/vllm/models/qwen4_exp; do \
      find "$SP" -name __pycache__ -type d -exec rm -rf {} + ; \
      find "$SP" -name '*.py' -exec sed -i \
        's/from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig/from transformers import Qwen4MoeConfig as Qwen4ExpConfig, Qwen4MoeTextConfig as Qwen4ExpTextConfig/' {} + ; \
    done
```

Put the Dockerfile and a copy of `patches/qwen4-exp-7c02656e8b.patch` in one build folder,
then:

```bash
docker build -t qwen4-vllm:7c02656e8b .
```

The base image keeps two copies of vLLM. The patch and the copy step keep both in sync;
patching only one of them is a common way to get the `NotImplementedError` below.

## Step 4: launch

The launcher takes the models directory, context, and port:

```bash
bash benchmarks/qwen4-35a3/launch-qwen4-mtp2.sh "$HOME/qwen4/models" 153600 8000
```

Default environment knobs: `MODE=mtp2`, `UTIL=0.93`, `SEQ=2`, `BATCHED=8192`,
`CACHE=on`, `TOOLS=1`, `IMAGE=qwen4-vllm:7c02656e8b`. Set `MODE=no-spec` for a baseline,
`MODE=mtp1` or `MODE=mtp3` for the other depths, and `KEYFILE=...` to add Bearer auth.

If you would rather run Docker by hand, the full command is in the launcher. The two flags
people get wrong are `--entrypoint vllm` (the base image's entrypoint is already
`vllm serve`) and the mount of the **models parent** directory.

## Step 5: test

```bash
KEY=$(cat "${KEYFILE:-$HOME/.config/qwen4/api_key}")
curl -s http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $KEY"

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Say OK."}],
       "max_tokens":16,"chat_template_kwargs":{"enable_thinking":false}}'
```

Tool calls work through the XML parser. Thinking text goes to `reasoning_content`.

## Measured (single session, not n=5)

One Arc Pro B70, 153,600 context, MTP2, greedy, thinking off. Prompt 40 tokens, output 400
tokens.

| Metric | Value |
|---|---|
| Decode, MTP2 | 112.2 and 113.9 token/s (two runs) |
| Decode, no speculation | ~74 token/s (earlier run, same card) |
| Decode, MTP1 / MTP3 | ~108 / ~107 token/s (earlier runs) |
| Mean acceptance length, MTP2 | 2.13 and 2.24 in this session; 1.99 in the earlier image revision |
| Prefill | ~3,100 token/s (31k-token prompt, engine log) |
| Model memory on GPU | 20.67 GiB |
| N-gram table in host RAM | 19.07 GiB |
| KV cache | 197,889 tokens, 1.29x at 153,600 |
| Startup | ~2m55s including a 40-second QSA warmup |

Decode moves with the text. Low-acceptance prose can sit near 100 token/s.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `401 Unauthorized` | Key mismatch. Watch out for a different service or container reusing the same container name and port. |
| `Connection refused` | Still starting. Wait for `Application startup complete.` |
| `torch.OutOfMemoryError ... 38.15 GiB` | The overlay is not in use, so the draft fell back to Transformers. Check the architecture line and the mount path. |
| `NotImplementedError: Qwen4Exp currently supports CUDA and ROCm only` | The patch landed in only one of the two vLLM copies. Rebuild and check both. |
| Decode around 9 token/s | `VLLM_XPU_ENABLE_XPU_GRAPH=1` is missing. |
| KV cache errors | Lower `--max-model-len` or raise utilization in small steps. |
| Tool calls appear as plain text | Parser mismatch. Keep `qwen3_xml`. |

## Limits

- One full-length request at a time.
- Text only. Image input was not validated on XPU.
- The checkpoint keeps about 81% top-1 agreement with the full FP8 model in the publisher's
  held-out test. It is a quantized model, not the base model.
- The PR is in flux. `7c02656e8b` is the tested commit; the current PR head is a different,
  stacked change.
- Do not run a second GPU workload at the same time. Two large jobs can hang the `xe` driver
  with `GuC -ENOTRECOVERABLE`.

## Credits

XPU implementation: Artur Fierka, [vllm-project/vllm#71939](https://github.com/vllm-project/vllm/pull/71939),
stacked on [vllm-project/vllm#71866](https://github.com/vllm-project/vllm/pull/71866).
Checkpoint: [Twu31](https://huggingface.co/Twu31/Qwen4-35B-A3B-INT4-W4A16-LowLatency).
Base model: [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B). The patch is redistributed
under vLLM's Apache-2.0 license.
