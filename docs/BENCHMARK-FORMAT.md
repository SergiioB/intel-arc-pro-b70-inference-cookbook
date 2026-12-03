# Stable Cross-Model Benchmark Format

Use this contract when rerunning the B70 vLLM phase-separated campaign on another model. It keeps model results comparable without pretending that request-side vLLM measurements are llama-bench engine metrics.

## 1. Campaign identity

Record these values before launch:

| Field | Required value |
|---|---|
| Hardware | GPU model and visible VRAM, CPU, RAM, OS, kernel, GPU driver/runtime |
| Image | Pullable repository plus immutable digest |
| Software | Observed in-container vLLM and `vllm-xpu-kernels` versions |
| Model | Repository, exact revision, local artifact, quantization, file sizes and hashes |
| Model features | MTP layer/tensor presence, tokenizer and chat-template identity |
| Local changes | Ordered patch names and SHA-256 hashes |
| Runtime | Context, scheduler budget, GPU memory utilization, max sequences, cache mode |
| Power | Operator-selected configured cap, separate from measured draw |
| Evidence | UTC run ID, protocol version, status, harness and compiler identities |

A changed image, package, model revision, quantization, tokenizer, chat template, prompt file, patch, scheduler budget, context, or memory setting starts a new result generation.

## 2. Tokenizer calibration and prompt classes

Calibrate rendered messages inside the tested image. Count tokens with:

```python
encoded = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)
actual_tokens = len(encoded["input_ids"])
```

Never use `len(tokenizer(prompt))` or `len(BatchEncoding)`. Save the exact messages and hashes after the chat template is applied.

Use two prompt classes:

- **Compact fixed benchmark system prompt:** all standard p512 through p8192 cells. Keep it short enough to reach p512 and hash it.
- **Full Pi system prompt:** p9445 historical control and all full-context cells. Hash it separately.

Every generated request set contains six calibrated prompts per coordinate: one same-shape warmup plus five measured prompts. Put unique entropy at the start of every cold prompt while preserving the exact target token count.

## 3. Required phase-separated matrix

### Cold input phase

| Coordinate | Output | Prompt class |
|---|---:|---|
| p512, p2048, p4096, p6144, p8192 | g1 | Compact benchmark prompt |
| p131071 | g1 | Full Pi prompt |

### Decode phase

| Prompt | Outputs | Prompt class |
|---|---|---|
| p512 | g32, g128, g256, g512 | Compact benchmark prompt |
| p8192 | g32, g128, g256, g512 | Compact benchmark prompt |
| p9445 historical control | g128 | Full Pi prompt |
| p130944 | g128 | Full Pi prompt |
| p130560 | g512 | Full Pi prompt |

Run the full matrix for no-spec and for every supported MTP depth. For the current preserved-MTP Qwen model, the modes are no-spec, MTP1, MTP2, and MTP4. Mark an unsupported mode `not supported`; never synthesize a row.

Keep cache/resident-prefix and concurrency campaigns separate from this C1 cold-prefix matrix.

## 4. Warmup and exact output

For every mode and coordinate:

1. Start from the declared server mode.
2. Run one full-output request with the same prompt and output shape.
3. Discard that warmup.
4. Run five measured C1 requests.
5. Require exact endpoint prompt tokens in every request.
6. For decode cells, set `ignore_eos=true` so all measured requests return the requested output length.

A g1 input cell does not need `ignore_eos`. If a decode request stops early, retain it as excluded evidence, rerun the complete affected cell with forced exact output, and point the compiler to the replacement. Never mix partial and exact outputs in one median.

## 5. Cache and speculation validation

The cold-prefix matrix uses prefix caching enabled so it matches the production feature state, but every measured prompt must remain cold:

- entropy comes first, before any shared text;
- the target rendered length is unchanged;
- snapshot `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries` around each measured cell;
- accepted cold cells require cache-hit delta `0`;
- cache query delta must agree with actual prompt tokens;
- absolute process-wide counter values do not need to be zero.

For MTP modes, diff proposed and accepted token counters and report acceptance. For no-spec, require no proposed MTP tokens. Preserve prompt hashes across modes and report output-text parity separately. Matching prompt shape does not prove matching output.

Output parity is a JSON field, not a footnote. Any row whose model carries a
drafter must publish `spec_parity`:

```json
"spec_parity": {
  "status": "lossless | lossy | unmeasured",
  "items": 329,
  "identity": "329/329",
  "check": "drafted vs serial greedy, thinking off, temp 0",
  "evidence": {"commit": "<40-hex>", "url": "<commit-pinned link>"}
}
```

`items` and `identity` are the number of fixed items run and the count whose
greedy text matched the undrafted arm exactly. Omit the field and the catalog
renders `unmeasured`: the speed is then a speed-only observation, never that
model's answer. A route measured once as lossy stays labelled until a re-run on
a named stack shows otherwise.

## 6. Capacity and isolation gates

Before each model load:

- no llama.cpp or vLLM process;
- no running inference container;
- approximately 31,000 MiB or more B70 `visible_avail` on an empty 32 GB card;
- one server and one campaign harness only.

After load:

| Free VRAM | Allowed scope |
|---:|---|
| Below 500 MiB | Abort |
| 500 to 1,023 MiB | Isolated C1 capacity observation only |
| 1,024 to 2,047 MiB | Staged C1 research |
| 2,048 MiB or more | Preferred C1 performance work |
| 3,072 MiB or more | Target for mixed or concurrent work |

Logged KV capacity must exceed prompt plus requested output before a full-context cell starts. A server loading at 131,072 is not a completed 128K claim.

## 7. Timing definitions

**C1** means one active measured request and no queued request.

| Published column | Formula and source |
|---|---|
| TTFT | Client monotonic request send to first SSE output token |
| Cold input rate | Actual endpoint prompt tokens / client TTFT |
| Client post-first rate | `(completion tokens - 1) / (request end - first generated token)` |
| Client post-first TPOT | `(request end - first generated token) / (completion tokens - 1)` |
| End to end | Client monotonic request send to request completion |

Cold input rate includes scheduling, uncached prompt processing, and first-token work. It is not isolated engine prefill and must not be labeled llama-bench `pp`.

Client post-first rate is request-side. It must not be labeled engine-native vLLM decode. Do not compare either column directly with llama-bench `pp` or `tg` without a matched timing definition and explicit comparison classification.

### Harness integrity and anti-reward-hacking

When an agent or tuning loop writes both the kernel/runtime change and the benchmark, it can inadvertently optimize the test instead of the engine. Every publishable measurement must clear four integrity checks:

1. **Freeze the harness before editing code:** Pin the prompt file (SHA-256), output budget, sampling settings, and timing script before running the candidate, and give the baseline arm the exact same treatment. Never count a speedup produced by relaxing a test constraint.
2. **Representative workloads (no predictability inflation):** Repetitive filler prompts (such as synthetic NIAH haystacks or low-entropy text) artificially inflate speculative acceptance and distort long-context timings. Label NIAH cells explicitly as retrieval/capacity probes; back public decode and speculative-acceptance rates with non-repetitive natural text or code prompts under model-card sampling.
3. **Explicit three-way precision disclosure:** State **weights, activations, and KV cache precision** (`auto`/BF16, `fp8`, `k8v4`, `4bit_nc`, etc.) beside every published rate and call out any precision change between arms. Lowering KV cache precision is valid only when disclosed next to the speed number and paired with a served quality/perplexity delta against the BF16/`auto` KV reference.
4. **No flattering numerator/denominator arithmetic:** Keep TTFT, cold input rate, per-request sustained decode (`>= 128` output tokens; never headline short 20-token bursts), and multi-stream aggregate throughput (`C > 1`) in separate columns. Never fold prefill and decode into one headline rate or report batch throughput as single-user latency.

## 8. Stable public tables

Publish six separate views:

1. Cold input rate: p512, p2048, p4096, p6144, p8192, full p131071.
2. Decode at p512: g32, g128, g256, g512.
3. Decode at p8192: g32, g128, g256, g512.
4. Historical control: p9445/g128.
5. Full-context decode: p130944/g128 and p130560/g512, with MTP acceptance.
6. Exclusions and replacements.

Near every table group, state units, C1, `n=5`, cache state, timing source, configured cap, exact image, observed vLLM/kernel versions, and E2/E4/E5 status. Report medians by default. Keep more precise values and dispersion in JSON.

## 9. Evidence layout

```text
results/vllm-pi-prefill-decode-matrix-<UTC>-<PID>/
  manifest.txt
  package-versions.txt
  prompts/<coordinate>.json
  no-spec/
    manifest.txt
    server.log
    metrics-before.txt
    metrics-after.txt
    monitor.jsonl
    <coordinate>/results.json
  mtp1/
  mtp2/
  mtp4/
  summary.json
  tables.md
```

Each per-cell result must retain raw request/SSE timestamps, exact endpoint tokens, finish reason, cache and MTP counter deltas, output text or hash, failures, and warmup separation. Each mode retains launch configuration, server log, VRAM snapshot, telemetry, and cleanup state.

Preserve failed, contaminated, superseded, and early-EOS evidence. Label it; do not delete it.

## 10. Compile before copying numbers

```bash
python3 benchmarks/b70-compile-prefill-decode-matrix.py "$RUN_ROOT" \
  --output "$RUN_ROOT/summary.json"
python3 benchmarks/render-prefill-decode-tables.py "$RUN_ROOT/summary.json" \
  > "$RUN_ROOT/tables.md"
python3 benchmarks/render-prefill-decode-svg.py "$RUN_ROOT/summary.json" \
  --dashboard docs/assets/b70-prefill-decode-dashboard.svg \
  --method docs/assets/b70-benchmark-method.svg
```

The compiled `summary.json` is the canonical numeric source. Public tables must be rendered from it or checked cell by cell against it. Never copy a number from terminal output, an earlier post, or a nearby campaign.

## 11. Publication gate

A result may enter README, portfolio, recommendation, social, or leaderboard copy only when:

1. Every required supported cell completed with one warmup and five exact measured requests.
2. The compiler passes prompt parity, token counts, cache semantics, mode completion, exclusions, and server-error checks.
3. Image digest, observed package versions, model revision, patch order/hashes, runtime settings, power provenance, and raw evidence are present.
4. C1 input, C1 post-first output, cache/resident, and concurrency results remain separate.
5. Proposed wording labels medians, units, timing source, cache state, configured cap, evidence tier, exclusions, and correctness scope.
6. A new quantization format, kernel optimization, or serving recipe also passes every [release gate](#release-gates).

Speed is not correctness evidence. State output parity, token/logit/KL parity, or task-quality evidence only when directly tested.

### Release gates

These gates apply to a new quantization format, a kernel optimization, or a serving recipe before any public speed or quality claim. A missing gate blocks publication; it is not a footnote. Record each gate's result in the route's results `README.md` and link it from the catalog record.

| Gate | Requirement | Fails when |
|---|---|---|
| R1 Delivery | Out-of-tree plugin on a stock upstream engine (`vllm.general_plugins` entry point, or the SGLang / llama.cpp extension point), or a minimal ordered patch set rebased on a named upstream commit and listed in `IMAGE-AND-PATCH-MATRIX.md`. New paths are opt-in; the stock path stays reproducible. | The route needs a standalone engine fork, changes model routing outside the new path, or drops an engine feature (graph replay, prefix cache, tool parser, speculation) without saying so. |
| R2 Fail-closed loading | Unknown tensor types, unmatched or unused sidecar keys, and kernel argument-count mismatches raise an error before memory is allocated. A negative test proves each refusal. | A missing or unused tensor is skipped silently. |
| R3 Bit-exact controls | Every path that claims identity proves it by SHA-256: a `-0.0f` zero-bias run matches the feature-off run, and drafted greedy output equals serial greedy output at the same server config (`spec_parity`, §5). | Identity rests on a passing unit test or a smoke prompt. |
| R4 Quality diff | (a) Task battery with exact-answer items, a structured tool-call round trip (request, parsed call, tool result, final answer), and long-context and multi-turn items. (b) Same prompts, same seeds, per-item diff against the reference or incumbent route: fixed IDs, broken IDs, and the verbatim failing outputs. (c) Logit drift against the reference on a fixed token set: mean and tail KLD plus top-1 agreement. | Only an aggregate score, only KLD, or only a speed table is published. |
| R5 Incumbent first | The incumbent route runs with no silent slow fallback (Triton or eager path, CPU graph split, per-step FP32 weight cast) at the measured shape. Single-stream decode is compared with the incumbent at that shape. Speculation is lossless under R3. | The candidate is measured against a degraded incumbent, or micro-tuning starts before these gaps are closed. |
| R6 Measurement | Quiet host (§6), interleaved A/B (`base -> candidate -> base`) in one session, frozen harness/prompt/sampling shared identically by baseline and candidate, per-cell telemetry (`act_mhz`, temperature, card power and energy), explicit weights/activations/KV precision disclosure, and non-repetitive prompts (`>= 128` output tokens for sustained decode; NIAH labeled separately as retrieval/capacity). Public rates use the model card's default sampling and thinking mode; greedy is for exactness checks only. | Arms ran in different sessions, telemetry is missing, KV or weight precision changed silently, repetitive/short-burst prompts inflate tok/s or spec acceptance, or a greedy rate is published as the speed. |
| R7 Stranger reproduction | (a) Conversion: converter script in a public repository, exact base-model revision, calibration-set builder and its SHA-256, per-tensor SHA-256 manifest of the output. (b) Serving: image pinned by `@sha256:` digest, pinned model and plugin revisions, launch flags identical to the measured shape, public harness and grader with private paths removed. | Any step needs a private path, an unpublished image, a local-only build, or an unstated flag. |
| R8 Claim boundary | Name every model family, quantization, and SKU tested. A format is called general only after a second, non-Qwen dense family and one MoE model pass R4. Portable quantization math (rate-distortion, KLD, task diff) is reported apart from SKU-specific kernel speed, which covers B60/B70 Xe2 only unless another device was measured live. | One dense model stands in for a format, or a B70 speedup is worded as a cross-hardware result. |

Public tools for R4 and R7 live in [`tools/eval-diff/`](../tools/eval-diff/README.md): the endpoint diff (exactness, tool calling, logprob drift) and the per-tensor checkpoint verifier. `scripts/check-release-gates.py` machine-checks the table above, the tools, and every benchmark record measured on or after 2026-11-29 that publishes a tok/s rate (declared sampling, greedy labeled `sampling.use = "exactness-only"`, engine pinned by `@sha256:` digest or source commit, no private path).

## 12. Cookbook publication checklist

- Update README with current stack, the six stable views, workload-based mode choice, one matrix command, evidence links, dashboard SVG, and correctness limitation.
- Put the new result first in `REAL-WORLD-PI-BENCHMARKS.md`; keep previous runs below with their original status.
- Update `FULL-SETUP-COMMANDS.md` only when the tested image, packages, model, patch hashes/order, launch interface, or matrix command changes.
- Stage a compact public `results/<date>-summary.json`; do not publish private host paths or require a local-only image.
- Update every portfolio post that repeats a changed number. Copy and embed the generated dashboard and method SVGs byte-identically; retain corrections and historical tables with clear generation labels.
