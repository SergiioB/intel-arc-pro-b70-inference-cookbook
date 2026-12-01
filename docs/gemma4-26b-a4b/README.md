# Gemma-4-26B-A4B-it on Intel Arc Pro B70

This directory is the family hub for Gemma-4-26B-A4B-it serving on this hardware. One route is measured. It is
a capacity-and-quality study of a 26B-total / 4B-active MoE in the HF-INT4-G16 v2 generation, not a tuned
production recipe, and it carries a disclosed quality shortfall rather than a clean pass.

## Choose a route

| Route | Hardware | Artifact and serving goal | Start here |
|---|---|---|---|
| vLLM XPU, HF-INT4-G16 v2 MoE Full-H GPTQ | One B70 | MoE in `hf_int4_g16/2` at a 32,768-token context, measured with fp8 KV (serve with `--kv-cache-dtype auto` as of 2026-12-01, `DNR-049`): offline KL beats RTN on three domains, the export is bit-verified, and all 205 linear modules plus 30 expert namespaces serve on the native backend | [Receipts](../../results/gemma4-26b-a4b/hf-int4-g16-moe-gptq-20261130/SUMMARY.md), catalog record `gemma4-26b-a4b-vllm-hf-int4-g16-moe-gptq-32k-20261130` |

## Measured shape to quote

| Field | Value |
|---|---|
| Base model | `google/gemma-4-26B-A4B-it` revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Architecture | 30 layers (5 full-attention, 25 sliding), hidden 2,816, 128 experts at expert-intermediate 704 |
| Quantization | `hf_int4_g16/2`, `full_h_uncentered_gptq_v1`: 205 dense linears plus 11,520 expert matrices, with 943 of 3,840 experts on RTN because they fell below the 2,816-token threshold |
| Decode, 256 output tokens, n=3 medians | 78.49 / 24.18 / 10.90 tok/s at depth 0 / 8K / 32K with fp8 KV; 86.03 / 58.18 at 0 / 8K with `auto` KV ([A/B receipt](../../results/gemma4-26b-a4b/kv-dtype-ab-20261201/SUMMARY.md)) |
| Offline causal KL versus RTN W4A16 | −34.1% WT2, −38.3% code, −56.9% OOD chat; paired 95% CIs exclude zero on all three |
| Deterministic battery | 20/26, with four post-tool synthesis misses after correct parsed calls |

## What changed on 2026-12-01

- **Serve with `--kv-cache-dtype auto`, not `fp8`.** A same-session A/B on the 2026-11-30 checkpoint moved 8K
  decode from 24.21 to 58.18 tok/s and 8K prefill from 386 to 611 tok/s when only the KV dtype changed. The
  plugin backend had no effect. `auto` halves KV capacity to 187,123 tokens, which still holds 5.7 concurrent
  32K requests. [Receipt](../../results/gemma4-26b-a4b/kv-dtype-ab-20261201/SUMMARY.md), closed arm `DNR-049`.
- **The 2026-11-30 KL and perplexity numbers were measured without BOS.** The GPTQ corpus builder did not add
  Gemma's BOS to any row, and Gemma is out of distribution without it: the BF16 reference scores WikiText-2
  perplexity 723 on those rows. That is the leading explanation for the failed served-versus-offline perplexity gate; a BOS re-run tests
  it. The pending plugin v0.4.1 change (vllm-hf-int4-g16-xpu PR #1) adds BOS to every row and refuses a corpus
  without it. Do not quote the 2026-11-30 KL reductions as a
  quality result until the BOS re-run is recorded.

## Do not mix

- The 0K decode rate with deep-context rates. The 32K cell is prefill-dominated (235 s TTFT) and decodes at
  10.90 tok/s; quoting 78.49 as "the model's speed" describes a different workload.
- The offline W4A8 KL rows with served behaviour. The served-versus-offline PPL parity gate fails at 11.19%
  WT2 and 5.12% code with its cause under test (the BOS-less corpus, above), so the simulator is not a proxy for the served engine.
- This MoE row with the dense Qwen3.8-27B rows. Different model, different quantization inventory, different
  context limit, different sampling source.
- Its 20/26 battery with a clean quality pass. There is no per-item diff against an incumbent route and no
  logit drift for this artifact yet.

## Claim boundary

One host, one card at 230 W, single stream, one artifact, one generation, and a live window that overlapped one
niced CPU core on the host. The route is provisional: the calibration-corpus builder and the negative-loading
tests are not republished here, and no second family has passed the same gates, so nothing on this page is a
general-format claim.

## Related authorities

- Measurement and release gates: [BENCHMARK-FORMAT.md](../BENCHMARK-FORMAT.md)
- Image and patch compatibility: [IMAGE-AND-PATCH-MATRIX.md](../IMAGE-AND-PATCH-MATRIX.md)
- Generated numeric view: [BENCHMARK-CATALOG.md](../BENCHMARK-CATALOG.md)
