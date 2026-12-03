#!/usr/bin/env python3
"""vllm-hf-int4-g16-xpu live arm runner: one arm = one vLLM boot on one or two B70s.

Per arm (all optional, selected by --steps):
  ppl    served PPL on the frozen WT2 + code eval windows (prompt_logprobs), same rows every arm
  ladder decode tok/s / TTFT / prefill tok/s at fixed prompt depths, greedy, ignore_eos, n reps
  niah   needle at 50% depth for each requested context, exact-string hit

Writes <out>/<arm>.json and keeps the server log at <out>/<arm>.server.log.
Run on the host (not in a container); it drives docker.

Example (one card; pass each DRM node of the card with --device):
  python3 b70-hf-int4-g16-live-arms.py --device $CARD --device $RENDER --plugin ./vllm-hf-int4-g16-xpu \
    --model ./Qwen3.8-27B-HF-INT4-G16-GPTQ --corpus ./corpus.pt --cache ./cache --out ./arms \
    --arm Q2_k8v4 --kv turboquant_k8v4 --env HF_INT4_G16_MODE=auto --steps ppl,ladder
Each arm gets its own VLLM_CACHE_ROOT (/cache/vllm-<arm>): vLLM's compile cache key omits plugin env (DNR-050).
"""
import argparse, hashlib, json, math, os, re, shlex, subprocess, sys, time, urllib.request
from pathlib import Path

IMAGE = "vllm/vllm-openai-xpu:v0.31.0@sha256:95ac815038c4b3537b173798bfe3b89bdf525a52bd653cd14d4deb01f1062be7"


def sh(cmd, timeout=60):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def post(base, path, payload, timeout=3600):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream(base, payload, timeout=7200):
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = last = None; n = 0; text = []; usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            obj = json.loads(line[5:])
            usage = obj.get("usage") or usage
            for ch in obj.get("choices") or []:
                if ch.get("text"):
                    now = time.perf_counter(); first = first or now; last = now
                    n += 1; text.append(ch["text"])
    ctoks = int(usage.get("completion_tokens", n)); ptoks = int(usage.get("prompt_tokens", 0))
    ttft = (first or time.perf_counter()) - t0
    dec = (ctoks - 1) / (last - first) if first and last and last > first else 0.0
    return {"prompt_tokens": ptoks, "completion_tokens": ctoks, "ttft_s": round(ttft, 3),
            "prefill_tps": round(ptoks / ttft, 1) if ttft > 0 else 0.0, "decode_tps": round(dec, 2),
            "text": "".join(text)}


def boot(a, arm, env, kv, max_len, util, out):
    name = f"v050-{arm}"
    sh(["docker", "rm", "-f", name])
    log = out / f"{arm}.server.log"
    devs = [x for d in a.device for x in ("--device", d)]
    envs = []
    for k, v in {"ZE_AFFINITY_MASK": "0" if a.cards == "1" else "0,1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                 "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_INT4_G16_BACKEND": "native",
                 "VLLM_CACHE_ROOT": f"/cache/vllm-{arm}", "TRITON_CACHE_DIR": "/cache/triton",
                 "XDG_CACHE_HOME": "/cache/xdg",
                 # Dual-B70 contract (cookbook docs/DUAL-B70-TP2.md): oneCCL simple algorithms, loopback rendezvous.
                 **({"CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD": "4294967296", "CCL_SYCL_REDUCE_SCATTER_SIMPLE_THRESHOLD": "4294967296",
                     "CCL_SYCL_ALLGATHERV_SIMPLE_THRESHOLD": "4294967296", "CCL_SYCL_ALLTOALL_TMP_BUF": "1",
                     "CCL_KVS_IFACE": "lo", "FI_TCP_IFACE": "lo", "VLLM_HOST_IP": "127.0.0.1"} if a.cards == "2" else {}),
                 **env}.items():
        envs += ["-e", f"{k}={v}"]
    serve = (f"vllm serve /model --served-model-name m --host 127.0.0.1 --port {a.port} "
             f"--max-model-len {max_len} --max-num-seqs 4 --max-num-batched-tokens 2048 "
             f"--gpu-memory-utilization {util} --kv-cache-dtype {kv} --no-enable-prefix-caching "
             f"--trust-remote-code {a.extra}")
    # Two cards: per-worker ZE_AFFINITY_MASK patch, then require its spawn and worker markers (tp2-entry.sh).
    # The patch exits non-zero on vLLM 0.31.0 (two of its anchors are upstream); the markers are the check.
    tp2 = ("python3 /patches/patch_vllm_worker_affinity.py; "
           "V=$(cd / && python3 -c 'import vllm,os;print(os.path.dirname(vllm.__file__))') && "
           "grep -q B70_WORKER_AFFINITY_SPAWN $V/v1/executor/multiproc_executor.py && "
           "grep -q '\\[B70_WORKER_AFFINITY\\] pid=' $V/v1/worker/xpu_worker.py && ") if a.cards == "2" else ""
    inner = ("set -o pipefail; cp -r /plugin_ro /tmp/plugin_src && "
             "pip install --no-deps --no-build-isolation -e /tmp/plugin_src >/tmp/pip.log 2>&1 && "
             f"{tp2}exec {serve}")
    cmd = (["docker", "run", "-d", "--name", name, "--group-add", "video", "--group-add", "render",
            "--ipc=host", "--network", "host"] + (["--cap-add", "SYS_PTRACE", "-v", "/dev/dri/by-path:/dev/dri/by-path:ro"]
                                                  if a.cards == "2" else [])
           + devs + envs + ["-v", f"{a.plugin}:/plugin_ro:ro", "-v", f"{a.model}:/model:ro",
                            "-v", f"{a.cache}:/cache"] + (["-v", f"{a.patches}:/patches:ro"] if a.cards == "2" else [])
           + ["--entrypoint", "bash", IMAGE, "-lc", inner])
    p = sh(cmd, 60)
    if p.returncode:
        raise RuntimeError(p.stderr)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1500:
        st = sh(["docker", "inspect", "-f", "{{.State.Status}}", name]).stdout.strip()
        if st in ("exited", "dead"):
            log.write_text(sh(["docker", "logs", name], 60).stdout + sh(["docker", "logs", name], 60).stderr)
            raise RuntimeError(f"{name} exited during boot; see {log}")
        try:
            post(a.base, "/tokenize", {"model": "m", "prompt": "hi"}, timeout=5)
            return name, round(time.perf_counter() - t0, 1)
        except Exception:
            time.sleep(3)
    raise RuntimeError(f"{name} boot timeout")


# A .pt corpus (the plugin's corpus builder output) is read inside the pinned image, which has torch, so this
# script stays stdlib-only. A .json corpus with the same keys is read directly.
CORPUS_DUMP = ("import json, torch; c = torch.load('/c.pt', map_location='cpu', weights_only=True); "
               "print(json.dumps({'meta': {'eval_start_pos': int(c.get('meta', {}).get('eval_start_pos', 1))}, "
               "'cal_rows': [list(map(int, r)) for r in c['cal_rows'][:64]], "
               "'wt_eval_rows': [list(map(int, r)) for r in c['wt_eval_rows']], "
               "'code_eval_rows': [list(map(int, r)) for r in c['code_eval_rows']]}))")


def load_corpus(path):
    if path.endswith(".json"):
        return json.loads(Path(path).read_text())
    p = sh(["docker", "run", "--rm", "--network", "none", "-v", f"{Path(path).resolve()}:/c.pt:ro",
            "--entrypoint", "python3", IMAGE, "-c", CORPUS_DUMP], 600)
    if p.returncode:
        raise RuntimeError(f"corpus dump failed: {p.stderr[-800:]}")
    return json.loads(p.stdout)


def served_ppl(a, corpus):
    c = load_corpus(corpus)
    start = int(c.get("meta", {}).get("eval_start_pos", 1))
    res = {"eval_start_pos": start}
    # wt2/code: the frozen 512-token eval windows.  long4k: 8 sequences of 8 concatenated
    # calibration rows (4,096 tokens), scored only at positions >= 512, so most scored
    # tokens attend over a cached (compressed) prefix.  Same rows in every arm.
    cal = [list(map(int, r)) for r in c["cal_rows"][:64]]
    if len(cal) < 64 or any(len(r) != 512 for r in cal):
        raise ValueError(f"corpus needs 64 cal_rows of 512 tokens for long4k; got {len(cal)} rows")
    for key in ("wt_eval_rows", "code_eval_rows"):
        if not c[key] or any(len(r) <= start for r in c[key]):
            raise ValueError(f"corpus {key} is empty or has a row no longer than eval_start_pos {start}")
    domains = (("wt2", [list(map(int, r)) for r in c["wt_eval_rows"]], start),
               ("code", [list(map(int, r)) for r in c["code_eval_rows"]], start),
               ("long4k", [sum(cal[8 * i:8 * i + 8], []) for i in range(8)], 512))
    for dom, rows, first in domains:
        nll = []
        for row in rows:
            plp = post(a.base, "/v1/completions", {"model": "m", "prompt": row, "max_tokens": 1,
                                                   "temperature": 0.0, "prompt_logprobs": 1})["choices"][0]["prompt_logprobs"]
            if len(plp) != len(row):
                raise RuntimeError(f"server returned {len(plp)} prompt logprobs for a {len(row)}-token row")
            nll += [-float(plp[p][str(row[p])]["logprob"]) for p in range(first, len(row))]
        # Stored rounded to 1e-5 nats: identity checks on these arrays are exact at that resolution.
        res[dom] = {"ppl": math.exp(sum(nll) / len(nll)), "n_tokens": len(nll), "nll": [round(x, 5) for x in nll]}
        print(f"  ppl {dom}: {res[dom]['ppl']:.5f} ({len(nll)} tok)", flush=True)
    return res


FILLER = ("The telemetry archive logs routine environmental readings across industrial sensor stations "
          "including barometric pressure, ambient humidity, voltage stability, and cooling flow rates. ")


def filler_prompt(a, target, needle=None):
    per = post(a.base, "/tokenize", {"model": "m", "prompt": "\n".join(
        f"Log entry {i:06d}: {FILLER}" for i in range(20))})["count"] / 20.0
    n = max(4, int((target - 120) / per))
    lines = [f"Log entry {i:06d}: {FILLER}" for i in range(n)]
    if needle:
        # The per-line estimate overshoots by ~100 tokens at 128K, so a NIAH prompt aimed at max_len would be
        # rejected (prompt + max_tokens > max_len).  Tokenize and drop filler lines until it fits `target`.
        def build(k):
            ls = [f"Log entry {i:06d}: {FILLER}" for i in range(k)]
            ls[k // 2] = (f"IMPORTANT RECORD {k // 2}: The secret verification code for project B70 is {needle}. "
                          "Remember this exact code.")
            return ("Read the following archive carefully and answer the question at the end with ONLY the exact "
                    "code.\n\n" + "\n".join(ls) + "\n\nQuestion: What is the exact secret verification code for "
                    "project B70 mentioned in the archive? Reply with the exact code only.\nAnswer: The code is")
        while True:
            p = build(n)
            over = post(a.base, "/tokenize", {"model": "m", "prompt": p})["count"] - target
            if over <= 0:
                return p
            n -= int(over / per) + 1
    return "\n".join(lines) + "\nSummarize the readings:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--env", default="", help="K=V,K=V extra container env")
    ap.add_argument("--kv", default="auto")
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--util", default="0.90")
    ap.add_argument("--cards", default="1", choices=["1", "2"])
    ap.add_argument("--device", action="append", required=True,
                    help="DRM node to pass through (repeat: the card and render node of every GPU used)")
    ap.add_argument("--extra", default="")
    ap.add_argument("--patches", default=str(Path(__file__).resolve().parent.parent / "patches"), help="cookbook patches/ dir (two-card runs only)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--plugin", required=True, help="vllm-hf-int4-g16-xpu source tree (mounted read-only)")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--corpus", default="")
    ap.add_argument("--steps", default="ppl,ladder")
    ap.add_argument("--depths", default="0,8192,32768")
    ap.add_argument("--niah", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--battery-script", default=str(Path(__file__).resolve().parent.parent / "tools" / "eval-diff" /
                                                   "eval_diff_and_tools_greedy_nothink.py"))
    ap.add_argument("--port", type=int, default=8096)
    a = ap.parse_args()
    extra = shlex.split(a.extra)  # the serve command runs under bash, so tokenize like a shell
    tps = []
    for i, x in enumerate(extra):
        m = re.fullmatch(r"--tensor-parallel-size(?:=(.*))?|-tp=?(.*)", x)
        if m:
            value = m.group(1) if m.group(1) is not None else m.group(2)
            tps.append(value if value else (extra[i + 1] if i + 1 < len(extra) else ""))
    if len(tps) > 1 or (tps and not tps[0].isdigit()):
        ap.error(f"--extra must give --tensor-parallel-size once with a number; got {tps}")
    tp = tps[0] if tps else "1"
    if len(set(a.device)) != len(a.device) or len(a.device) != 2 * int(a.cards) or tp != a.cards:
        ap.error(f"--cards {a.cards} needs {2 * int(a.cards)} --device nodes (card and render node per GPU) and "
                 f"--tensor-parallel-size {a.cards} in --extra; got {len(set(a.device))} distinct nodes and TP {tp}")
    a.base = f"http://127.0.0.1:{a.port}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env = dict(kv.split("=", 1) for kv in a.env.split(",") if kv)
    rec = {"arm": a.arm, "env": env, "kv": a.kv, "max_len": a.max_len, "cards": a.cards, "tensor_parallel_size": int(tp), "extra": a.extra, "model": a.model,
           "plugin_head": subprocess.run(["git", "-C", a.plugin, "rev-parse", "HEAD"], capture_output=True, text=True,
                                         check=True).stdout.strip(),
           "plugin_dirty_diff_sha": hashlib.sha256(subprocess.run(["git", "-C", a.plugin, "diff"], capture_output=True,
                                                                   check=True).stdout).hexdigest(),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    name = None
    try:
        name, rec["boot_s"] = boot(a, a.arm, env, a.kv, a.max_len, a.util, out)
        print(f"[{a.arm}] booted in {rec['boot_s']} s", flush=True)
        logs = sh(["docker", "logs", name], 60)
        txt = logs.stdout + logs.stderr
        for key in ("Maximum concurrency", "XPU KV cache size"):
            rec[key] = [l.split("]")[-1].strip() for l in txt.splitlines() if key in l][-1:]
        steps = a.steps.split(",")
        if "ppl" in steps:
            rec["ppl"] = served_ppl(a, a.corpus)
        if "ppl2" in steps:  # second pass in the same boot: separates per-boot from per-run variation
            rec["ppl2"] = served_ppl(a, a.corpus)
        if "ladder" in steps:
            stream(a.base, {"model": "m", "prompt": "Hello", "max_tokens": 16, "temperature": 0})  # warm
            rec["ladder"] = {}
            for d in [min(int(x), a.max_len - 400) for x in a.depths.split(",") if x]:
                prompt = filler_prompt(a, d) if d else "Write a long story about a lighthouse keeper."
                runs = [stream(a.base, {"model": "m", "prompt": prompt, "max_tokens": 256, "temperature": 0,
                                        "ignore_eos": True, "stream": True,
                                        "stream_options": {"include_usage": True}}) for _ in range(a.reps)]
                for r in runs:
                    r.pop("text")
                med = lambda k: sorted(r[k] for r in runs)[len(runs) // 2]
                rec["ladder"][str(d)] = {"runs": runs, "median_decode_tps": med("decode_tps"),
                                         "median_ttft_s": med("ttft_s"), "median_prefill_tps": med("prefill_tps")}
                print(f"  depth {d}: prompt {runs[0]['prompt_tokens']} decode {med('decode_tps')} tok/s "
                      f"ttft {med('ttft_s')} s prefill {med('prefill_tps')} tok/s", flush=True)
        if "battery" in steps:
            # 26-item greedy quality battery (verbatim outputs + top-k logprobs); decode reads the KV cache, so
            # this is the per-item diff that covers the compressed-KV decode path.
            bat = out / f"{a.arm}.battery.json"
            p = sh(["python3", a.battery_script, "run",
                    "--base-url", f"{a.base}/v1", "--model", "m", "--out", str(bat), "--seed", "4242",
                    "--sampling-mode", "greedy", "--timeout", "600"], 3600)
            if p.returncode:
                raise RuntimeError(f"battery failed: {p.stderr[-800:]}")
            b = json.loads(bat.read_text())
            rec["battery"] = {"file": bat.name, "passed": sum(1 for i in b["items"] if i.get("passed")),
                              "items": len(b["items"]), "battery_sha256": b.get("battery_sha256")}
            print(f"  battery: {rec['battery']['passed']}/{rec['battery']['items']}", flush=True)
        if "niah" in steps:
            rec["niah"] = []
            for i, d in enumerate(min(int(x), a.max_len - 100) for x in a.niah.split(",") if x):
                needle = f"XMX-{7310 + 111 * i}-ARC-{d}"
                r = stream(a.base, {"model": "m", "prompt": filler_prompt(a, d, needle), "max_tokens": 24,
                                    "temperature": 0, "stream": True, "stream_options": {"include_usage": True}})
                r.update(target=d, needle=needle, hit=needle in r["text"])
                rec["niah"].append(r)
                print(f"  niah {d}: prompt {r['prompt_tokens']} hit={r['hit']} ttft {r['ttft_s']} s "
                      f"decode {r['decode_tps']} | {r['text'][:60]!r}", flush=True)
        rec["ok"] = True
    except Exception as e:  # recorded, not hidden: the arm JSON says what failed
        rec["ok"] = False; rec["error"] = repr(e)
        print(f"[{a.arm}] FAILED: {e!r}", flush=True)
    finally:
        if name:
            logs = sh(["docker", "logs", name], 120)
            (out / f"{a.arm}.server.log").write_text(logs.stdout + logs.stderr)
            txt = logs.stdout + logs.stderr
            rec["triton_fallback_lines"] = sum(1 for l in txt.splitlines() if "Triton runs it" in l or "fallback" in l.lower())
            sh(["docker", "rm", "-f", name], 120)
        rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        (out / f"{a.arm}.json").write_text(json.dumps(rec, indent=2))
    sys.exit(0 if rec["ok"] else 1)


if __name__ == "__main__":
    main()
