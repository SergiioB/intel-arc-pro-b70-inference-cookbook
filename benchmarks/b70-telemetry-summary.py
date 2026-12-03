#!/usr/bin/env python3
"""Per-step card telemetry for arms written by b70-hf-int4-g16-live-arms.py --telemetry-card.

usage: b70-telemetry-summary.py <arms_dir> <arm> [arm ...]
For each arm and step window (from the arm JSON's step_windows), per card: mean power (energy counter
delta / time), mean and minimum act_freq of gt0 while the card drew more than 60 W, peak package and VRAM
temperature, and the sample count.  Prints one line per arm, step and card, then JSON on the last line.
"""
import csv, json, sys, time
from datetime import datetime
from pathlib import Path

BUSY_W = 60.0


def ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z").timestamp()


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: b70-telemetry-summary.py <arms_dir> <arm> [arm ...]")
    d, out = Path(sys.argv[1]), {}
    for arm in sys.argv[2:]:
        rec = json.loads((d / f"{arm}.json").read_text())
        rows = list(csv.DictReader(open(d / rec["telemetry_file"])))
        cards = sorted({k.split("_")[0] for k in rows[0] if k != "t"})
        out[arm] = {"power_cap_w": rec.get("power_cap_w"), "steps": {}}
        for step, (t0, t1) in rec["step_windows"].items():
            w = [r for r in rows if ts(t0) <= float(r["t"]) <= ts(t1) + 1]
            if len(w) < 3:
                continue
            out[arm]["steps"][step] = {}
            for c in cards:
                e = [(float(r["t"]), int(r[f"{c}_energy_uj"])) for r in w if r[f"{c}_energy_uj"]]
                pw = [(e[i + 1][1] - e[i][1]) / 1e6 / (e[i + 1][0] - e[i][0]) for i in range(len(e) - 1)]
                busy_f = [int(r[f"{c}_act_freq_mhz"]) for r, p in zip(w[1:], pw) if p > BUSY_W and r[f"{c}_act_freq_mhz"]]
                temp = lambda k: max(int(r[f"{c}_{k}"]) for r in w if r[f"{c}_{k}"]) / 1000
                s = {"samples": len(w), "seconds": round(e[-1][0] - e[0][0], 1),
                     "mean_power_w": round((e[-1][1] - e[0][1]) / 1e6 / (e[-1][0] - e[0][0]), 1),
                     "busy_fraction": round(sum(p > BUSY_W for p in pw) / len(pw), 3),
                     "busy_freq_mean_mhz": round(sum(busy_f) / len(busy_f)) if busy_f else None,
                     "busy_freq_min_mhz": min(busy_f) if busy_f else None,
                     "pkg_max_c": temp("pkg_c_milli"), "vram_max_c": temp("vram_c_milli")}
                out[arm]["steps"][step][c] = s
                print(f"{arm:20s} {step:15s} {c}: {s['mean_power_w']:6.1f} W mean, busy {s['busy_fraction']:.0%} at "
                      f"{s['busy_freq_mean_mhz']} MHz (min {s['busy_freq_min_mhz']}), pkg {s['pkg_max_c']} C, "
                      f"vram {s['vram_max_c']} C, {s['seconds']} s")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
