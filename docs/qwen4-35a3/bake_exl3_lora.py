#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bake the pi-adapted LoRA into the abliterated Qwen4 EXL3 checkpoint in place.

Requires NumPy and an xe-serve checkout at the pinned v0.17.1 tag (its
tools/quantize_glm5_mtp_exl3.py is the EXL3 mul1 codec). Set XE_SERVE_EXL3_TOOL
to that file if the cookbook checkout is not a sibling of an xe-serve checkout.
Defaults: ~/models/qwen4-abliterated-exl3-4.0 and ~/models/pi-adapted-lora.

NOTE: 6 bpw requantization noise (~4-5% RMS) is far larger than the LoRA delta
(~0.07-0.16% RMS); read the recipe's quality caveat before using the result.

For each of the 40 full-attention projections (layers 3,7,...,39 x q/k/v/o):
  W_nk_old = decode_exl3(orig trellis/suh/svh)      # EXL3 mul1, bits2=12 (6 bpw)
  W_nk_tgt = W_nk_old + (alpha/r) * B @ A           # alpha/r = 64/32 = 2.0
  new trellis/suh/svh = EXL3 mul1 encode(W_nk_tgt)  # same 16x16 trellis, 6 bpw,
                                                    # same mul1 scalar 0x83DCD12D
Shapes/dtypes/n_bytes are unchanged, so only tensor payload bytes are patched in place.
Original tensor bytes are backed up first; a restore script is written.

Encoder: xe-serve tools/quantize_glm5_mtp_exl3.py (exact port of src/qwen4_exl3.hpp
and kernels/qwen4_exl3.cl), with an equivalent-but-64x-faster free-start beam DP
(deduplicates the 65536-state seed frontier) and sign-vector suh +/-1 / svh = +/-std
(the engine decode contract W(k,n) = suh[k] * (H128 T H128)[k,n] * svh[n] permits any
suh/svh values).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

TOOL = os.environ.get(
    "XE_SERVE_EXL3_TOOL",
    os.path.join("..", "xe-serve", "tools", "quantize_glm5_mtp_exl3.py"),
)
sys.path.insert(0, os.path.dirname(os.path.abspath(TOOL)))
import quantize_glm5_mtp_exl3 as q  # noqa: E402

HOME = os.path.expanduser("~")
MODEL = os.environ.get("QWEN4_EXL3_MODEL", os.path.join(HOME, "models", "qwen4-abliterated-exl3-4.0"))
LORA = os.environ.get("QWEN4_LORA", os.path.join(HOME, "models", "pi-adapted-lora"))
BACKUP = os.environ.get("QWEN4_LORA_BAKE_BACKUP", os.path.join(HOME, "models", "qwen4-lora-bake-backup"))
STAGE = BACKUP + "/staging"
REPORT_JSON = os.path.join(BACKUP, "lora-merge-validation.json")
MUL1 = 0x83DCD12D
BITS2 = 12
LAYERS = list(range(3, 40, 4))
PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_PREFIX = "base_model.model.model.language_model.layers."


# ------------------------------------------------------------------------------------
# Fast exact-equivalent free-start beam DP (window 0: 65536 unique states, not 65536*64)
# ------------------------------------------------------------------------------------
def fast_full_dp(targets: np.ndarray, bits2: int, beam: int, chunk: int = 8) -> np.ndarray:
    ds = q.bit_shifts(bits2)
    nt = targets.shape[0]
    allst = np.arange(65536, dtype=np.uint32)
    lut = q._LUT_B[allst]
    out = np.zeros((nt, 256), dtype=np.uint32)
    for c0 in range(0, nt, chunk):
        c1 = min(c0 + chunk, nt)
        tg = targets[c0:c1]
        n = c1 - c0
        rows = np.arange(n)
        em = (lut[None, :] - tg[:, 0:1]) ** 2
        w = min(beam, 65536)
        part = np.argpartition(em, w - 1, axis=1)[:, :w] if w < 65536 else np.tile(np.arange(65536)[None, :], (n, 1))
        cur_states = allst[part].astype(np.uint32)
        cur_cost = np.take_along_axis(em, part, axis=1)
        hist_states = [cur_states.copy()]
        hist_parent = [np.zeros((n, w), dtype=np.int32)]
        for j in range(1, 256):
            d = int(ds[j])
            cand = ((cur_states[:, :, None] << np.uint32(d)) & np.uint32(0xFFFF)) + \
                   np.arange(1 << d, dtype=np.uint32)[None, None, :]
            ce = (q._LUT_B[cand.reshape(-1)].reshape(n, cur_states.shape[1], -1) -
                  tg[:, j:j + 1, None]) ** 2
            total = (ce + cur_cost[:, :, None]).reshape(n, -1)
            width = min(beam, total.shape[1])
            if width < total.shape[1]:
                part = np.argpartition(total, width - 1, axis=1)[:, :width]
            else:
                part = np.arange(total.shape[1])[None, :].repeat(n, 0)
            cur_cost = np.take_along_axis(total, part, axis=1)
            parent = (part // (1 << d)).astype(np.int32)
            cur_states = np.take_along_axis(cand.reshape(n, -1), part, axis=1).astype(np.uint32)
            hist_states.append(cur_states.copy())
            hist_parent.append(parent)
        st = np.zeros((n, 256), dtype=np.uint32)
        b = cur_cost.argmin(axis=1)
        for k in range(255, 0, -1):
            st[:, k] = hist_states[k][rows, b]
            b = hist_parent[k][rows, b]
        st[:, 0] = hist_states[0][rows, b]
        out[c0:c1] = st
    return out


def fast_quantize(targets: np.ndarray, bits2: int, beam: int, rounds: int,
                  seam_beam: int, chunk: int = 8) -> np.ndarray:
    st = fast_full_dp(targets, bits2, beam, chunk)
    st = q._seam_repair(st, targets, bits2, seam_beam, min(chunk, 16))
    best = q._measured_cost(st, targets, bits2)
    for _ in range(rounds):
        cand = q._interior_beam(st, targets, bits2, beam, "beam", chunk)
        cand = q._seam_repair(cand, targets, bits2, seam_beam, min(chunk, 16))
        c = q._measured_cost(cand, targets, bits2)
        if c < best:
            best, st = c, cand
    return st


def fast_encode(base: str, w_nk: np.ndarray, bits2: int, beam: int, rounds: int,
                seam_beam: int, seed: int = 0, chunk: int = 8):
    n, k = w_nk.shape
    if k % 128 or n % 128:
        raise RuntimeError(f"{base}: EXL3 needs N,K multiples of 128, got {n}x{k}")
    suh, svh = q.sign_vectors(base, k, n, seed)
    wt = np.ascontiguousarray(w_nk.T, dtype=np.float32)
    t_raw = q.h_transform(wt * suh[:, None] * svh[None, :])
    if not np.isfinite(t_raw).all():
        raise RuntimeError(f"{base}: non-finite after H128 transform")
    std = float(np.sqrt(np.mean(t_raw * t_raw, dtype=np.float64)))
    if not math.isfinite(std) or std <= 0.0:
        raise RuntimeError(f"{base}: zero/non-finite std")
    t_norm = t_raw * (1.0 / std)
    targets = q._tile_targets(t_norm, bits2)
    states = fast_quantize(targets, bits2, beam, rounds, seam_beam, chunk)
    stream = q.states_to_stream(states, bits2)
    trellis = q.stream_to_trellis(stream, k, n, bits2)
    suh_st = suh.astype(np.float16)
    svh_st = (svh * np.float32(std)).astype(np.float16)
    return trellis.astype(np.uint16), suh_st, svh_st


# ------------------------------------------------------------------------------------
# Worker: one projection
# ------------------------------------------------------------------------------------
_PARAMS = {}


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _worker(task: dict) -> dict:
    base = task["base"]
    shard = task["shard"]
    p = _PARAMS
    rd = q.StReader(shard)
    # Fail-closed: verify mul1 scalar is the mul1 codebook multiplier we encode with
    mul1 = struct.unpack("<I", rd.raw(base + ".mul1"))[0]
    if mul1 != MUL1:
        raise RuntimeError(f"{base}: mul1 scalar 0x{mul1:08x} != 0x{MUL1:08x}")
    tr = rd.data(base + ".trellis").astype(np.uint16)
    suh = rd.data(base + ".suh").view(np.float16)
    svh = rd.data(base + ".svh").view(np.float16)
    K, N = suh.shape[0], svh.shape[0]
    if tr.shape != (K // 16, N // 16, 8 * BITS2):
        raise RuntimeError(f"{base}: unexpected trellis shape {tr.shape} for K={K} N={N}")

    t0 = time.monotonic()
    W_old = q.decode_matrix(tr, suh, svh, BITS2)  # [K, N]
    W_old_nk = np.ascontiguousarray(W_old.T)      # [N, K]

    lr = q.StReader(p["lora_path"])
    A = lr.data(LORA_PREFIX + f"{task['layer']}.self_attn.{task['proj']}.lora_A.weight")
    B = lr.data(LORA_PREFIX + f"{task['layer']}.self_attn.{task['proj']}.lora_B.weight")
    if A.shape != (32, K) or B.shape != (N, 32):
        raise RuntimeError(f"{base}: LoRA shapes A{A.shape} B{B.shape} vs weight N={N} K={K}")
    delta = (np.float32(p["scale"]) * (B @ A)).astype(np.float32)  # [N, K]
    W_tgt = W_old_nk + delta

    t1 = time.monotonic()
    tr2, suh2, svh2 = fast_encode(base, W_tgt, BITS2, p["beam"], p["rounds"],
                                  p["seam_beam"], p["seed"], p["chunk"])
    t2 = time.monotonic()

    W_new = q.decode_matrix(tr2, suh2, svh2, BITS2).T.astype(np.float32)  # [N, K]
    err = W_new - W_tgt
    sig = float(np.sum(W_tgt.astype(np.float64) ** 2))
    noise = float(np.sum(err.astype(np.float64) ** 2))
    ref_rms = float(np.sqrt(np.mean(W_tgt.astype(np.float64) ** 2)))
    d_rms = float(np.sqrt(np.mean(delta.astype(np.float64) ** 2)))
    stats = {
        "base": base, "shape_NK": [N, K],
        "snr_db_vs_W_plus_delta": 10.0 * math.log10(sig / max(noise, 1e-30)),
        "max_abs_err": float(np.max(np.abs(err))),
        "mean_abs_err": float(np.mean(np.abs(err), dtype=np.float64)),
        "rms_err": float(np.sqrt(noise / err.size)),
        "rms_ref": ref_rms,
        "delta_rms": d_rms,
        "delta_rel_rms": d_rms / ref_rms,
        "delta_max_abs": float(np.max(np.abs(delta))),
        "ms_err_noise_over_delta": float(np.sqrt(noise / max(float(np.sum(delta.astype(np.float64) ** 2)), 1e-30))),
    }
    # Stage output bytes (little-endian; same n_bytes as original)
    tr_bytes = np.ascontiguousarray(tr2, dtype="<u2").tobytes()
    suh_bytes = np.ascontiguousarray(suh2, dtype="<f2").tobytes()
    svh_bytes = np.ascontiguousarray(svh2, dtype="<f2").tobytes()
    if len(tr_bytes) != rd.get(base + ".trellis")["nbytes"] or \
       len(suh_bytes) != rd.get(base + ".suh")["nbytes"] or \
       len(svh_bytes) != rd.get(base + ".svh")["nbytes"]:
        raise RuntimeError(f"{base}: staged tensor byte size mismatch")
    os.makedirs(p["stage"], exist_ok=True)
    outs = {}
    for suf, data in (("trellis", tr_bytes), ("suh", suh_bytes), ("svh", svh_bytes)):
        path = os.path.join(p["stage"], f"{base}.{suf}.new")
        with open(path, "wb") as f:
            f.write(data)
        outs[suf] = {"path": path, "sha256": _sha256(data), "nbytes": len(data)}
    stats["timing"] = {"decode_s": t1 - t0, "encode_s": t2 - t1,
                       "verify_s": time.monotonic() - t2}
    stats["staged"] = outs
    stats["orig_info"] = {
        suf: {"shard": shard, "offset": rd.get(base + "." + suf)["off"],
              "nbytes": rd.get(base + "." + suf)["nbytes"],
              "sha256": _sha256(rd.raw(base + "." + suf))}
        for suf in ("trellis", "suh", "svh")
    }
    return stats


def _init_worker(params: dict):
    global _PARAMS
    _PARAMS = params


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exl3-tool", default=TOOL)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--lora", default=LORA)
    ap.add_argument("--backup", default=BACKUP)
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seam-beam", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true", help="stage/validate only; do not patch")
    ap.add_argument("--apply", action="store_true", help="patch model shards in place (after backup)")
    args = ap.parse_args()
    if not args.dry_run and not args.apply:
        ap.error("pass --dry-run (stage + validate) or --apply (stage + validate + patch in place)")
    if args.dry_run and args.apply:
        ap.error("--dry-run and --apply are mutually exclusive")

    model = args.model
    backup = args.backup
    stage = os.path.join(backup, "staging")
    t_start = time.monotonic()

    # --- preflight checks ---
    qcfg = json.load(open(os.path.join(model, "quantization_config.json")))
    ix = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    acfg = json.load(open(os.path.join(args.lora, "adapter_config.json")))
    r, alpha = int(acfg["r"]), float(acfg["lora_alpha"])
    if r != 32 or alpha != 64 or abs(alpha / r - args.scale) > 1e-9:
        raise RuntimeError(f"adapter r={r} alpha={alpha} scale={alpha/r} != expected {args.scale}")
    # Sanity: live service-free slot; check free space (need ~2.5x 205 MiB + slack)
    st = os.statvfs(backup if os.path.isdir(backup) else os.path.dirname(os.path.abspath(model)))
    free = st.f_bavail * st.f_frsize
    if free < 2 * 1024**3:
        raise RuntimeError(f"not enough free space: {free/2**30:.2f} GiB")

    tasks = []
    for layer in LAYERS:
        for proj in PROJS:
            base = f"model.language_model.layers.{layer}.self_attn.{proj}"
            ts = qcfg["tensor_storage"].get(base)
            if ts is None:
                raise RuntimeError(f"missing {base} in quantization_config")
            if ts.get("bits_per_weight") != 6 or ts.get("quant_format") != "exl3":
                raise RuntimeError(f"{base}: expected 6 bpw exl3, got {ts.get('bits_per_weight')} {ts.get('quant_format')}")
            if ts.get("mul1_multiplier") != MUL1:
                raise RuntimeError(f"{base}: mul1_multiplier 0x{ts.get('mul1_multiplier'):x} != 0x{MUL1:x}")
            shard_name = ix.get(base + ".trellis")
            if not shard_name:
                raise RuntimeError(f"missing index entry for {base}.trellis")
            tasks.append({"base": base, "layer": layer, "proj": proj,
                          "shard": os.path.join(model, shard_name)})
    # Largest first for load balance
    order = {"q_proj": 0, "o_proj": 1, "k_proj": 2, "v_proj": 3}
    tasks.sort(key=lambda t: (order[t["proj"]], -t["layer"]))
    print(f"[merge] {len(tasks)} projections, model={model}, lora={args.lora}, "
          f"beam={args.beam} rounds={args.rounds} seam_beam={args.seam_beam} "
          f"workers={args.workers} free={free/2**30:.2f} GiB", flush=True)

    os.makedirs(stage, exist_ok=True)
    params = {"beam": args.beam, "rounds": args.rounds, "seam_beam": args.seam_beam,
              "seed": args.seed, "chunk": args.chunk, "scale": args.scale,
              "lora_path": os.path.join(args.lora, "adapter_model.safetensors"),
              "stage": stage}
    func = _worker
    ctx = mp.get_context("fork")
    results = []
    done = 0
    t0 = time.monotonic()
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(params,)) as pool:
        for res in pool.imap_unordered(func, tasks, chunksize=1):
            results.append(res)
            done += 1
            print(f"[merge] {done:2d}/{len(tasks)} {res['base']} "
                  f"snr={res['snr_db_vs_W_plus_delta']:.2f}dB "
                  f"max|err|={res['max_abs_err']:.4g} mean|err|={res['mean_abs_err']:.4g} "
                  f"delta_rel={res['delta_rel_rms']:.5f} "
                  f"(dec {res['timing']['decode_s']:.1f}s enc {res['timing']['encode_s']:.1f}s) "
                  f"[{time.monotonic()-t0:.0f}s]", flush=True)
    results.sort(key=lambda x: x["base"])
    snr = np.array([r["snr_db_vs_W_plus_delta"] for r in results])
    print(f"[merge] encoded+validated {len(results)} projections in {time.monotonic()-t0:.0f}s; "
          f"SNR min {snr.min():.2f} median {float(np.median(snr)):.2f} max {snr.max():.2f} dB; "
          f"max|err| worst {max(r['max_abs_err'] for r in results):.4g}; "
          f"mean|err| range {min(r['mean_abs_err'] for r in results):.4g}.."
          f"{max(r['mean_abs_err'] for r in results):.4g}", flush=True)

    report = {
        "generator": "bake_exl3_lora.py",
        "model": model, "lora": args.lora,
        "lora_scale": args.scale, "bits2": BITS2, "bpw": 6,
        "encoder": {"beam": args.beam, "rounds": args.rounds,
                    "seam_beam": args.seam_beam, "seed": args.seed,
                    "codebook": "mul1", "mul1_const": f"0x{MUL1:08x}"},
        "validation_metric": "decode(new EXL3 trellis/suh/svh) vs "
                             "(decode(original trellis/suh/svh) + scale * B @ A), float32",
        "projections": results,
        "summary": {
            "n_projections": len(results),
            "snr_db_min": float(snr.min()),
            "snr_db_median": float(np.median(snr)),
            "snr_db_max": float(snr.max()),
            "max_abs_err_worst": float(max(r["max_abs_err"] for r in results)),
            "mean_abs_err_min": float(min(r["mean_abs_err"] for r in results)),
            "mean_abs_err_max": float(max(r["mean_abs_err"] for r in results)),
            "delta_rel_rms_min": float(min(r["delta_rel_rms"] for r in results)),
            "delta_rel_rms_max": float(max(r["delta_rel_rms"] for r in results)),
        },
    }
    os.makedirs(os.path.dirname(REPORT_JSON), exist_ok=True)
    if not args.apply:
        with open(REPORT_JSON + ".dryrun", "w") as f:
            json.dump(report, f, indent=1)
        print(f"[merge] DRY RUN: staged in {stage}; validation -> {REPORT_JSON}.dryrun; "
              f"model NOT modified", flush=True)
        return 0

    # ---- backup originals + apply in place ----
    os.makedirs(backup, exist_ok=True)
    manifest = {"model": model, "backup_dir": backup, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "lora": args.lora, "lora_scale": args.scale, "tensors": []}
    for res in results:
        base = res["base"]
        for suf in ("trellis", "suh", "svh"):
            oi = res["orig_info"][suf]
            with open(oi["shard"], "rb") as f:
                f.seek(oi["offset"])
                orig = f.read(oi["nbytes"])
            if _sha256(orig) != oi["sha256"]:
                raise RuntimeError(f"{base}.{suf}: original tensor changed since staging")
            bpath = os.path.join(backup, f"{base}.{suf}.orig")
            with open(bpath, "wb") as f:
                f.write(orig)
            manifest["tensors"].append({
                "name": f"{base}.{suf}", "backup": bpath, "shard": oi["shard"],
                "offset": oi["offset"], "nbytes": oi["nbytes"],
                "orig_sha256": oi["sha256"], "new_sha256": res["staged"][suf]["sha256"],
            })
    with open(os.path.join(backup, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    # restore script
    with open(os.path.join(backup, "restore.py"), "w") as f:
        f.write(RESTORE_PY)
    print(f"[merge] backed up {len(manifest['tensors'])} original tensors to {backup}", flush=True)

    # Patch in place: group by shard, write new bytes at fixed offsets (same nbytes)
    try:
        by_shard = {}
        for res in results:
            base = res["base"]
            for suf in ("trellis", "suh", "svh"):
                oi = res["orig_info"][suf]
                by_shard.setdefault(oi["shard"], []).append(
                    (base, suf, oi, res["staged"][suf]))
        for shard, items in by_shard.items():
            with open(shard, "r+b") as f:
                for base, suf, oi, stg in items:
                    with open(stg["path"], "rb") as sf:
                        data = sf.read()
                    if len(data) != oi["nbytes"] or _sha256(data) != stg["sha256"]:
                        raise RuntimeError(f"{base}.{suf}: staged payload mismatch")
                    f.seek(oi["offset"])
                    f.write(data)
                f.flush()
                os.fsync(f.fileno())
            print(f"[merge] patched {len(items)} tensors in {os.path.basename(shard)}", flush=True)
        # verify readback
        for shard, items in by_shard.items():
            with open(shard, "rb") as f:
                for base, suf, oi, stg in items:
                    f.seek(oi["offset"])
                    data = f.read(oi["nbytes"])
                    if _sha256(data) != stg["sha256"]:
                        raise RuntimeError(f"{base}.{suf}: readback mismatch after patch")
    except Exception:
        # automatic restore from backup
        print("[merge] ERROR during apply -> restoring originals", file=sys.stderr, flush=True)
        for t in manifest["tensors"]:
            with open(t["shard"], "r+b") as f:
                f.seek(t["offset"])
                with open(t["backup"], "rb") as bf:
                    f.write(bf.read())
                f.flush(); os.fsync(f.fileno())
        raise
    report["applied"] = True
    report["backup_manifest"] = os.path.join(backup, "manifest.json")
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=1)
    print(f"[merge] DONE: patched {len(manifest['tensors'])} tensors in place; "
          f"validation -> {REPORT_JSON}; total {time.monotonic()-t_start:.0f}s", flush=True)
    return 0


RESTORE_PY = '''#!/usr/bin/env python3
"""Restore original EXL3 tensor bytes backed up by merge_exl3_lora.py."""
import json, os, hashlib, sys
here = os.path.dirname(os.path.abspath(__file__))
m = json.load(open(os.path.join(here, "manifest.json")))
for t in m["tensors"]:
    data = open(t["backup"], "rb").read()
    assert hashlib.sha256(data).hexdigest() == t["orig_sha256"], t["name"]
    with open(t["shard"], "r+b") as f:
        f.seek(t["offset"]); f.write(data); f.flush(); os.fsync(f.fileno())
    print("restored", t["name"])
print("restored", len(m["tensors"]), "tensors")
'''

if __name__ == "__main__":
    sys.exit(main())
