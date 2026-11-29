#!/usr/bin/env python3
"""Verify a downloaded Hugging Face HF-INT4-G16 checkpoint.

CPU-only; no torch, numpy, or GPU required. The verifier checks every tensor
payload and every non-weight file recorded in the public manifest. It is
independent of physical safetensors shard boundaries.

Example:
  python3 verify_public_hf_checkpoint.py \
    --manifest tensor_sha256_manifest.json \
    --checkpoint-dir ./Qwen3.8-27B-HF-INT4-G16-GPTQ

Exit status 0 means every tensor name exists exactly once; dtype, shape, numel,
payload length, and raw little-endian payload SHA-256 match; and every manifest
non-weight file (config, tokenizer, template, index, metadata) matches
bit-for-bit. Exit 1 is a verification mismatch. Exit 2 is a malformed or
unreadable manifest/checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any

CHUNK = 8 * 1024 * 1024
MANIFEST_SCHEMA = "hf_int4_g16_tensor_sha256/1"
REQUIRED_TENSOR_FIELDS = {"dtype", "shape", "numel", "payload_nbytes", "sha256"}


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


def sha256_stream(f, nbytes: int) -> str:
    h = hashlib.sha256()
    remaining = nbytes
    while remaining:
        chunk = f.read(min(CHUNK, remaining))
        if not chunk:
            raise IOError("short file read")
        h.update(chunk)
        remaining -= len(chunk)
    return h.hexdigest()


def sha256_tensor_payload(path: Path, payload_base: int, meta: dict[str, Any]) -> str:
    begin, end = meta["data_offsets"]
    nbytes = end - begin
    with path.open("rb", buffering=0) as f:
        f.seek(payload_base + begin)
        try:
            return sha256_stream(f, nbytes)
        except IOError as exc:
            raise IOError(f"{path.name}: short tensor payload read") from exc


def sha256_file(path: Path) -> tuple[str, int]:
    size = path.stat().st_size
    with path.open("rb", buffering=0) as f:
        return sha256_stream(f, size), size


def unsafe_archive_name(name: Any, *, allow_dirs: bool) -> bool:
    if not isinstance(name, str) or not name or name.startswith("/") or "\\" in name:
        return True
    parts = PurePosixPath(name).parts
    if any(part in {"", ".", ".."} for part in parts):
        return True
    return len(parts) != 1 and not allow_dirs


def load_checkpoint_headers(checkpoint_dir: Path) -> tuple[dict[str, tuple[Path, dict[str, Any], int]], list[str]]:
    """Return tensor -> (path, tensor metadata, payload base)."""
    index_path = checkpoint_dir / "model.safetensors.index.json"
    errors: list[str] = []
    tensor_locations: dict[str, tuple[Path, dict[str, Any], int]] = {}
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        weight_map = index.get("weight_map", {})
        if not isinstance(weight_map, dict):
            errors.append("model.safetensors.index.json weight_map is not an object")
            return tensor_locations, errors
        by_shard: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            if unsafe_archive_name(shard, allow_dirs=False):
                errors.append(f"unsafe shard name in index rejected: {shard!r}")
                continue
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
            if unsafe_archive_name(path.name, allow_dirs=False):
                errors.append(f"unsafe shard filename rejected: {path.name!r}")
                continue
            hdr, payload_base = read_header(path)
            for key, meta in hdr.items():
                if key == "__metadata__":
                    continue
                if key in tensor_locations:
                    errors.append(f"{key}: duplicate tensor name across shards")
                    continue
                tensor_locations[key] = (path, meta, payload_base)
    return tensor_locations, errors


def manifest_tensors(manifest: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows = manifest.get("tensors")
    if not isinstance(rows, list):
        return {}, ["manifest tensors field is not the schema-required list"]
    expected: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"tensor row {idx} is not an object")
            continue
        name = row.get("name")
        if not isinstance(name, str) or not name:
            errors.append(f"tensor row {idx} has no valid name")
            continue
        if name in expected:
            errors.append(f"duplicate tensor in manifest: {name}")
            continue
        missing = sorted(REQUIRED_TENSOR_FIELDS - set(row))
        if missing:
            errors.append(f"{name}: manifest row missing fields {missing}")
            continue
        expected[name] = row
    return expected, errors


def verify_nonweight_files(manifest: dict[str, Any], checkpoint_dir: Path) -> tuple[int, list[str]]:
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return 0, ["manifest has no non-empty files section; config/tokenizer/template bytes are not covered"]
    errors: list[str] = []
    verified = 0
    for name in sorted(files):
        want = files[name]
        if unsafe_archive_name(name, allow_dirs=True):
            errors.append(f"unsafe non-weight filename in manifest rejected: {name!r}")
            continue
        if not isinstance(want, dict) or not isinstance(want.get("sha256"), str):
            errors.append(f"{name}: files entry lacks sha256")
            continue
        path = checkpoint_dir / name
        if not path.is_file():
            errors.append(f"missing non-weight file: {name}")
            continue
        got_sha, got_size = sha256_file(path)
        if got_sha != want["sha256"]:
            errors.append(f"{name}: sha256 {got_sha} != {want['sha256']}")
            continue
        want_size = want.get("size_bytes")
        if want_size is not None and got_size != want_size:
            errors.append(f"{name}: size_bytes {got_size} != {want_size}")
            continue
        verified += 1
    return verified, errors


def verify(manifest_path: Path, checkpoint_dir: Path) -> int:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != MANIFEST_SCHEMA:
        print("ERROR: unsupported manifest schema %r" % manifest.get("schema"), file=sys.stderr)
        return 2
    expected, errors = manifest_tensors(manifest)
    locations, location_errors = load_checkpoint_headers(checkpoint_dir)
    errors.extend(location_errors)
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

    files_verified, file_errors = verify_nonweight_files(manifest, checkpoint_dir)
    errors.extend(file_errors)

    if errors:
        print("FAIL: public checkpoint does not match manifest", file=sys.stderr)
        for err in errors[:100]:
            print("  " + err, file=sys.stderr)
        if len(errors) > 100:
            print(f"  ... plus {len(errors)-100} more errors", file=sys.stderr)
        return 1
    print(f"PASS: {compared}/{len(expected)} tensor payloads and {files_verified}/{len(manifest.get('files', {}))} non-weight files match bit-for-bit", flush=True)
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
