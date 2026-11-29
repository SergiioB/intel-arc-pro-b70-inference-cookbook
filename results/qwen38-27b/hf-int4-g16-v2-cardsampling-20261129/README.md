# HF-INT4-G16 v2 Wave-2 card-sampling result bundle

Start with [`SUMMARY.md`](SUMMARY.md). It is the human-readable, sanitized summary of the 2026-11-29 Wave-2 GPU validation.

## Release-gate record for this publication slice

| Gate | Result | Evidence and boundary |
|---|---|---|
| R1 Delivery | Pass for the tested route | Out-of-tree `vllm-hf-int4-g16-xpu` plugin at pinned commit `8b6c4b78183af6f2041c046245554d861e82c4b8`, installed into the pinned stock vLLM XPU image; no engine fork is part of the measured route. |
| R2 Fail-closed loading | Pass at plugin-test scope | The full plugin suite passed 787/787 GPU tests at the candidate commit; the sanitized full pytest receipt is `phaseA_v030_gpu_pytest_sanitized.log`. This bundle does not separately republish every negative-loading test log. |
| R3 Bit-exact controls | Mixed | Serial/plugin control passed 9/9 bit-exact cells at M=1/2/4. Greedy drafted==serial passed only at depth 0 and failed at 8K/32K/128K, so MTP2 is labeled lossy at >=8K. |
| R4 Quality diff | Pass with regression disclosed | 26-item paired diff against GPTQ-G128 and EXL3 includes per-item fixed/broken IDs, verbatim mismatches, pass counts, and top-k logit drift. |
| R5 Incumbent first | Not a speedup claim | This bundle publishes absolute new-generation measurements and quality diffs; it does not claim a same-shape speedup over an incumbent route. |
| R6 Measurement | Pass for absolute measurements | n=3 card-sampling cells, fixed seeds, same session, per-cell timing, power, energy, frequency, and thermal telemetry. Greedy n=1 cells are labeled exactness-only. |
| R7 Stranger reproduction | Partial | Image digest, model revision, plugin commit, launch shape, sampling, and sanitized receipts are public. The full benchmark harness and prompt pack are not yet independently republished here, so catalog rows remain provisional. |
| R8 Claim boundary | Pass for scope | Claims are limited to Qwen3.8-27B HF-INT4-G16-GPTQ on one Intel Arc Pro B70. No B60, cross-hardware, MoE, or general-format claim is made. |

Publication consequence: the serial row is an absolute official-lab measurement, and the MTP2 probabilistic row is a lossy-at->=8K observation. Neither row is a losslessness proof or a speedup promotion.
