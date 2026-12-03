#!/usr/bin/env python3
"""End-to-end check of the TurboQuant mixed-prefill fast-path bug on one B70.

The bug: TurboQuant prefill takes a batched no-cache FlashAttention path when the batch-wide
max_query_len == max_seq_len.  A chunked continuation shares the step with a fresh prompt at least as
long as the continuation's whole sequence, so the condition holds and the continuation attends only to
its own new tokens, not to its cached first chunk.  Upstream fix: vllm-project/vllm#67789.

Each needle trial submits three prompts in one generate() call, in this order (FCFS scheduling):
  F  fresh, 1,800 tokens, max_tokens 1.  Step 1 schedules F whole and the first 248 tokens of A
     (2,048-token budget); F finishes in step 1.
  A  600 tokens: a passcode in its first 248 tokens, then distinct filler records, then a question.
  B  fresh.  Scenario "mixed": B has 1,000 tokens, so step 2 holds A's last 352 tokens (seq 600) and
     B (1,000 >= 600): max_query_len == max_seq_len, the buggy path.  Scenario "control": B has 500
     tokens (< 600): the path is not taken.  Scenario "alone": A by itself (no chunking).
For A, it records the greedy answer (pass = the passcode appears) and its prompt logprobs, compared
with A alone in the same boot: max and mean |delta| over positions 248..599 (the continuation).

Arms (each its own container; plugin installed because the checkpoint is HF-INT4-G16):
  bf16_kv        --kv-cache-dtype auto
  stock_tq_k8v4  turboquant_k8v4 on stock vLLM's TurboQuant backend (HF_INT4_G16_XE2_TQ_ATTN=0)
  plugin_tq_k8v4 turboquant_k8v4 on the plugin's Xe2 TurboQuant backend (per-request check, 957786f)

usage (host): b70-tq-mixed-prefill-repro.py --plugin DIR --model DIR --out DIR [--device ...] [--needles 8]
Prints one line per arm and scenario, writes <out>/<arm>.json and <out>/summary.json.
"""
import argparse, json, random, string, subprocess, sys
from pathlib import Path

IMAGE = "vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7"
F_LEN, A_LEN, A_FIRST, B_MIXED, B_CONTROL, BUDGET = 1800, 600, 248, 1000, 500, 2048
ARMS = {"bf16_kv": ("auto", {}),
        "stock_tq_k8v4": ("turboquant_k8v4", {"HF_INT4_G16_XE2_TQ_ATTN": "0"}),
        "plugin_tq_k8v4": ("turboquant_k8v4", {})}


def records(rng, n):
    """Distinct filler lines, so no prompt repeats a span."""
    out = []
    for _ in range(n):
        code = "".join(rng.choice(string.ascii_uppercase) for _ in range(3)) + f"-{rng.randrange(100, 999)}"
        out.append(f"Record {code}: shelf {rng.randrange(1, 90)}, weight {rng.randrange(100, 9999)} g, "
                   f"colour {rng.choice(['red', 'blue', 'green', 'amber', 'grey', 'teal', 'violet'])}.\n")
    return "".join(out)


def exact(tok, text, n, what):
    ids = bos(tok) + tok.encode(text, add_special_tokens=False)
    if len(ids) < n:
        raise ValueError(f"{what}: {len(ids)} tokens of filler, need {n}")
    return ids[:n]


def bos(tok):
    return [tok.bos_token_id] if tok.bos_token_id is not None else []


def build(tok, needle_idx):
    rng = random.Random(9000 + needle_idx)
    code = "-".join(str(rng.randrange(10)) for _ in range(4))
    head = bos(tok) + tok.encode(f"The vault passcode is {code}. Remember it.\n", add_special_tokens=False)
    tail = tok.encode("\nQuestion: What is the vault passcode?\nAnswer: The vault passcode is", add_special_tokens=False)
    if len(head) >= A_FIRST:
        raise ValueError("needle does not fit in A's first chunk")
    mid = tok.encode(records(rng, 200), add_special_tokens=False)[:A_LEN - len(head) - len(tail)]
    a = head + mid + tail
    f = exact(tok, records(random.Random(7000 + needle_idx), 600), F_LEN, "F")
    bm = exact(tok, records(random.Random(8000 + needle_idx), 400), B_MIXED, "B mixed")
    bc = bm[:B_CONTROL]
    assert len(a) == A_LEN and len(f) == F_LEN and F_LEN + A_FIRST == BUDGET
    return code, f, a, bm, bc


# Runs inside the pinned image, which has vLLM; this file itself stays stdlib-only.
INNER = ("import sys, importlib.util; from vllm import LLM, SamplingParams; from vllm.inputs import TokensPrompt; "
         "s = importlib.util.spec_from_file_location('repro', '/repro.py'); r = importlib.util.module_from_spec(s); "
         "s.loader.exec_module(r); r.inner(r.parse(sys.argv[1:]), LLM, SamplingParams, TokensPrompt)")


def inner(args, LLM, SamplingParams, TokensPrompt):
    llm = LLM(model="/model", max_model_len=4096, max_num_batched_tokens=BUDGET, max_num_seqs=4,
              enable_prefix_caching=False, enable_chunked_prefill=True, kv_cache_dtype=args.kv,
              gpu_memory_utilization=0.85, trust_remote_code=True)
    tok = llm.get_tokenizer()
    one = SamplingParams(max_tokens=1, temperature=0.0)
    ans = SamplingParams(max_tokens=12, temperature=0.0, prompt_logprobs=0)
    trials = []
    for i in range(args.needles):
        code, f, a, bm, bc = build(tok, i)
        res = {"needle": i, "code": code}
        for scen, batch in (("alone", [a]), ("mixed", [f, a, bm]), ("control", [f, a, bc])):
            ps = [TokensPrompt(prompt_token_ids=x) for x in batch]
            sp = [ans if x is a else one for x in batch]
            o = llm.generate(ps, sp, use_tqdm=False)[batch.index(a)]
            lp = [None] + [d[t].logprob for d, t in zip(o.prompt_logprobs[1:], a[1:])]
            res[scen] = {"text": o.outputs[0].text, "passed": code in o.outputs[0].text, "prompt_lp": lp}
        for scen in ("mixed", "control"):
            d = [abs(x - y) for x, y in zip(res[scen]["prompt_lp"][A_FIRST:], res["alone"]["prompt_lp"][A_FIRST:])]
            res[scen]["cont_max_abs_dlp"] = max(d)
            res[scen]["cont_mean_abs_dlp"] = sum(d) / len(d)
        trials.append(res)
    Path(args.result).write_text(json.dumps({"kv": args.kv, "trials": trials}))


def host(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    me = Path(__file__).resolve()
    summary = {"image": IMAGE, "lengths": {"F": F_LEN, "A": A_LEN, "A_first_chunk": A_FIRST, "B_mixed": B_MIXED,
                                           "B_control": B_CONTROL, "budget": BUDGET}, "arms": {}}
    for arm, (kv, env) in ARMS.items():
        devs = [x for d in args.device for x in ("--device", d)]
        envs = [x for k, v in {"ZE_AFFINITY_MASK": "0", "HF_HUB_OFFLINE": "1", "HF_INT4_G16_BACKEND": "native",
                               "HF_INT4_G16_MODE": "auto", "VLLM_CACHE_ROOT": f"/cache/vllm-repro-{arm}",
                               "TRITON_CACHE_DIR": "/cache/triton", **env}.items() for x in ("-e", f"{k}={v}")]
        inner_cmd = ("set -o pipefail; cp -r /plugin_ro /tmp/plugin_src && "
                     "pip install --no-deps --no-build-isolation -e /tmp/plugin_src >/tmp/pip.log 2>&1 && "
                     f"python3 -c \"{INNER}\" --kv {kv} --needles {args.needles} --result /out/{arm}.json")
        cmd = (["docker", "run", "--rm", "--name", f"tq-repro-{arm}", "--group-add", "video", "--group-add", "render",
                "--ipc=host", "--network", "none"] + devs + envs
               + ["-v", f"{args.plugin}:/plugin_ro:ro", "-v", f"{args.model}:/model:ro", "-v", f"{args.cache}:/cache",
                  "-v", f"{me}:/repro.py:ro", "-v", f"{out.resolve()}:/out", "--entrypoint", "bash", IMAGE, "-lc", inner_cmd])
        with open(out / f"{arm}.log", "w") as log:
            if subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode:
                sys.exit(f"{arm} failed; see {out / (arm + '.log')}")
        r = json.loads((out / f"{arm}.json").read_text())
        s = {}
        for scen in ("alone", "mixed", "control"):
            t = r["trials"]
            s[scen] = {"passed": sum(x[scen]["passed"] for x in t), "n": len(t)}
            if scen != "alone":
                s[scen]["cont_max_abs_dlp"] = max(x[scen]["cont_max_abs_dlp"] for x in t)
                s[scen]["cont_mean_abs_dlp"] = sum(x[scen]["cont_mean_abs_dlp"] for x in t) / len(t)
            print(f"{arm:15s} {scen:8s} needles {s[scen]['passed']}/{s[scen]['n']}"
                  + (f"  continuation |dlogprob| vs alone: mean {s[scen]['cont_mean_abs_dlp']:.4f} max {s[scen]['cont_max_abs_dlp']:.4f}"
                     if scen != "alone" else ""), flush=True)
        summary["arms"][arm] = {"kv": kv, "env": env, **s}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv"); ap.add_argument("--result")
    ap.add_argument("--plugin"); ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--cache")
    ap.add_argument("--device", action="append", default=[])
    ap.add_argument("--needles", type=int, default=8)
    return ap.parse_args(argv)


def main():
    args = parse()
    missing = [k for k in ("plugin", "model", "out", "cache") if not getattr(args, k)]
    if missing or not args.device:
        sys.exit(f"missing: {missing + ([] if args.device else ['device'])}")
    host(args)


if __name__ == "__main__":
    main()
