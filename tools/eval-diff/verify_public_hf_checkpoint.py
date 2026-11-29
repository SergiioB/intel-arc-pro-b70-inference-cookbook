#!/usr/bin/env python3
"""Verify a downloaded Hugging Face HF-INT4-G16 checkpoint against the
per-tensor SHA-256 manifest.  CPU-only; no torch, numpy, or GPU required.

Example:
  python3 verify_public_hf_checkpoint.py \
    --manifest tensor_sha256_manifest.json \
    --checkpoint-dir ./Qwen3.8-27B-HF-INT4-G16-GPTQ

Exit status 0 means every tensor name exists exactly once and its dtype, shape,
numel, payload length, and raw little-endian payload SHA-256 match the manifest.
The check is independent of physical shard boundaries, so it validates the
public 7-shard serialization against the pre-repack per-layer serialization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

CHUNK = 8 * 1024 * 1024


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        raw_n = f.read(8)
        if len(raw_n) != 8:
            raise ValueError(f"{path.name}: truncated safetensors header length")
        n = int.from_bytes(raw_n, "little")
        raw = f.read(n)
        if len(raw) != n:
            raise ValueError(f"{path.name}: truncated safetensors JSON header")
    return json.loads(raw), 8 + n


def sha256_tensor_payload(path: Path, payload_base: int, meta: dict[str, Any]) -> str:
    begin, end = meta["data_offsets"]
    nbytes = end - begin
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as f:
        f.seek(payload_base + begin)
        remaining = nbytes
        while remaining:
            chunk = f.read(min(CHUNK, remaining))
            if not chunk:
                raise IOError(f"{path.name}: short tensor payload read")
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def load_checkpoint_headers(checkpoint_dir: Path) -> tuple[dict[str, tuple[Path, dict[str, Any], int]], list[str]]:
    """Return tensor -> (path, tensor metadata, payload base)."""
    index_path = checkpoint_dir / "model.safetensors.index.json"
    errors: list[str] = []
    tensor_locations: dict[str, tuple[Path, dict[str, Any], int]] = {}
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        weight_map = index.get("weight_map", {})
        by_shard: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            by_shard.setdefault(shard, []).append(key)
        for shard, expected_keys in sorted(by_shard.items()):
            path = checkpoint_dir / shard
            if not path.is_file():
                errors.append(f"missing shard named in index: {shard}")
                continue
            hdr, payload_base = read_header(path)
            for key in expected_keys:
                if key not in hdr:
                    errors.append(f"{key}: absent from indexed shard {shard}")
                    continue
                if key in tensor_locations:
                    errors.append(f"{key}: duplicate tensor name")
                    continue
                tensor_locations[key] = (path, hdr[key], payload_base)
    else:
        shards = sorted(checkpoint_dir.glob("*.safetensors"))
        if not shards:
            errors.append(f"no model.safetensors.index.json and no *.safetensors in {checkpoint_dir}")
        for path in shards:
            hdr, payload_base = read_header(path)
            for key, meta in hdr.items():
                if key == "__metadata__":
                    continue
                if key in tensor_locations:
                    errors.append(f"{key}: duplicate tensor name across shards")
                    continue
                tensor_locations[key] = (path, meta, payload_base)
    return tensor_locations, errors


def verify(manifest_path: Path, checkpoint_dir: Path) -> int:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "hf-int4-g16-tensor-manifest/v1":
        print("ERROR: unsupported manifest schema %r" % manifest.get("schema"), file=sys.stderr)
        return 2
    expected = manifest["tensors"]
    locations, errors = load_checkpoint_headers(checkpoint_dir)
    missing = sorted(set(expected) - set(locations))
    extra = sorted(set(locations) - set(expected))
    for key in missing[:20]:
        errors.append(f"missing tensor: {key}")
    for key in extra[:20]:
        errors.append(f"extra tensor not in manifest: {key}")
    if len(missing) > 20:
        errors.append(f"... plus {len(missing)-20} more missing tensors")
    if len(extra) > 20:
        errors.append(f"... plus {len(extra)-20} more extra tensors")

    compared = 0
    for key in sorted(set(expected) & set(locations)):
        want = expected[key]
        path, meta, payload_base = locations[key]
        got_numel = 1
        for dim in meta["shape"]:
            got_numel *= dim
        got_nbytes = meta["data_offsets"][1] - meta["data_offsets"][0]
        meta_errors = []
        if meta["dtype"] != want["dtype"]:
            meta_errors.append("dtype %s != %s" % (meta["dtype"], want["dtype"]))
        if meta["shape"] != want["shape"]:
            meta_errors.append("shape %r != %r" % (meta["shape"], want["shape"]))
        if got_numel != want["numel"]:
            meta_errors.append("numel %r != %r" % (got_numel, want["numel"]))
        if got_nbytes != want["payload_nbytes"]:
            meta_errors.append("payload_nbytes %r != %r" % (got_nbytes, want["payload_nbytes"]))
        if meta_errors:
            errors.append(key + ": " + "; ".join(meta_errors))
            continue
        got_sha = sha256_tensor_payload(path, payload_base, meta)
        if got_sha != want["sha256"]:
            errors.append("%s: sha256 %s != %s" % (key, got_sha, want["sha256"]))
        compared += 1
        if compared % 256 == 0 or compared == len(expected):
            print(f"verified {compared}/{len(expected)} tensors", flush=True)

    if errors:
        print("FAIL: public checkpoint does not match manifest", file=sys.stderr)
        for err in errors[:100]:
            print("  " + err, file=sys.stderr)
        if len(errors) > 100:
            print(f"  ... plus {len(errors)-100} more errors", file=sys.stderr)
        return 1
    print(f"PASS: {compared}/{len(expected)} tensor payloads match bit-for-bit", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--checkpoint-dir", required=True, type=Path)
    args = ap.parse_args()
    try:
        return verify(args.manifest, args.checkpoint_dir)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
