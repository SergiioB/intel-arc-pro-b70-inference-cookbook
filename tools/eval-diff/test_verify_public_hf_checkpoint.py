#!/usr/bin/env python3
"""Synthetic CPU-only tests for the public checkpoint verifier."""

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verify_public_hf_checkpoint as vhc  # noqa: E402


def write_safetensors(path, tensors):
    header = json.dumps(tensors["header"], separators=(",", ":")).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + tensors["payload"])


def synthetic_checkpoint(root, shard_name="model-00001.safetensors", write_index=True):
    payload = struct.pack("<2f", 1.0, 2.0)
    header = {
        "weight": {
            "dtype": "F32",
            "shape": [2],
            "data_offsets": [0, len(payload)],
        }
    }
    write_safetensors(root / shard_name, {"header": header, "payload": payload})
    if write_index:
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": shard_name}}), encoding="utf-8")
    config = b'{"architectures":["Synthetic"],"hidden_size":2}\n'
    (root / "config.json").write_bytes(config)
    return payload, config


def synthetic_manifest(payload, config, files=True):
    rows = [{
        "name": "weight",
        "dtype": "F32",
        "shape": [2],
        "numel": 2,
        "payload_nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }]
    doc = {"schema": vhc.MANIFEST_SCHEMA, "tensors": rows}
    if files:
        doc["files"] = {
            "config.json": {"sha256": hashlib.sha256(config).hexdigest(), "size_bytes": len(config)},
            "model.safetensors.index.json": {"sha256": None},
        }
    return doc


class VerifyPublicCheckpointTest(unittest.TestCase):
    def verify_with(self, manifest_doc, checkpoint_root):
        manifest = checkpoint_root / "manifest.json"
        manifest.write_text(json.dumps(manifest_doc), encoding="utf-8")
        return vhc.verify(manifest, checkpoint_root)

    def test_synthetic_checkpoint_passes_tensor_and_file_verification(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload, config = synthetic_checkpoint(root)
            manifest = synthetic_manifest(payload, config)
            index_bytes = (root / "model.safetensors.index.json").read_bytes()
            manifest["files"]["model.safetensors.index.json"] = {"sha256": hashlib.sha256(index_bytes).hexdigest(), "size_bytes": len(index_bytes)}
            self.assertEqual(self.verify_with(manifest, root), 0)

    def test_index_shard_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload, config = synthetic_checkpoint(root)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "../outside.safetensors"}}), encoding="utf-8")
            manifest = synthetic_manifest(payload, config)
            manifest["files"].pop("model.safetensors.index.json")
            self.assertEqual(self.verify_with(manifest, root), 1)

    def test_nonweight_file_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload, config = synthetic_checkpoint(root)
            manifest = synthetic_manifest(payload, config)
            manifest["files"].pop("model.safetensors.index.json")
            (root / "config.json").write_bytes(b'{"architectures":["Tampered"]}\n')
            self.assertEqual(self.verify_with(manifest, root), 1)

    def test_manifest_without_files_section_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload, config = synthetic_checkpoint(root)
            manifest = synthetic_manifest(payload, config, files=False)
            self.assertEqual(self.verify_with(manifest, root), 1)

    def test_legacy_dict_tensor_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload, config = synthetic_checkpoint(root)
            manifest = synthetic_manifest(payload, config)
            manifest["tensors"] = {"weight": manifest["tensors"][0]}
            self.assertEqual(self.verify_with(manifest, root), 1)


if __name__ == "__main__":
    unittest.main()
