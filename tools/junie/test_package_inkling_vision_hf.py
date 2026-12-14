"""Unit tests for tools/junie/package_inkling_vision_hf.py."""
from __future__ import annotations

import importlib.util
import io
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import package_inkling_vision_hf as mod

HAS_ZSTANDARD = importlib.util.find_spec("zstandard") is not None


def _write_test_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(body)],
        }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        fh.write(body)


def _make_minimal_visual_dir(root: Path, *, sharded: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "vision_config": {
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "native_patch_size": 20,
            "adapter_merge_size": 2,
            "posemb_grid_size": 4,
            "projection_hidden_dim": 32,
            "text_hidden_size": 32,
            "mlp_ratio": 4.0,
            "layer_norm_eps": 1e-5,
        }
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")

    shard0_tensors = {
        "model.llm.embed.weight": ("BF16", [4, 16], b"\x00\x3f" * (4 * 16)),
        "model.visual.backbone.embeddings.patch_embedding.weight": ("BF16", [16, 1200], b"\x00\x3f" * (16 * 1200)),
        "model.visual.backbone.embeddings.position_embedding": ("F32", [16, 16], b"\x00\x00\x80\x3f" * (16 * 16)),
        "model.visual.backbone.embeddings.class_embedding": ("BF16", [16], b"\x00\x3f" * 16),
        "model.visual.backbone.embeddings.cls_position_embedding": ("BF16", [16], b"\x00\x3f" * 16),
    }
    shard1_tensors = {
        "model.visual.backbone.ln_pre.weight": ("F32", [16], b"\x00\x00\x80\x3f" * 16),
        "model.visual.backbone.ln_pre.bias": ("F32", [16], b"\x00\x00\x00\x00" * 16),
        "model.visual.proj_in.weight": ("BF16", [32, 64], b"\x00\x3f" * (32 * 64)),
        "model.visual.proj_out.weight": ("BF16", [32, 32], b"\x00\x3f" * (32 * 32)),
    }

    if sharded:
        _write_test_safetensors(root / "model-00001-of-00002.safetensors", shard0_tensors)
        _write_test_safetensors(root / "model-00002-of-00002.safetensors", shard1_tensors)
        wm = {k: "model-00001-of-00002.safetensors" for k in shard0_tensors}
        wm.update({k: "model-00002-of-00002.safetensors" for k in shard1_tensors})
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": wm}), encoding="utf-8"
        )
    else:
        merged = {**shard0_tensors, **shard1_tensors}
        _write_test_safetensors(root / "model.safetensors", merged)
    return root


class TestPackageInklingVisionHF(unittest.TestCase):
    def test_parse_hf_spec_defaults_to_pinned_revision_for_strata_repo(self) -> None:
        spec = mod.parse_hf_spec("https://huggingface.co/strata-engine/Inkling-2-Mini-Strata")
        self.assertEqual(spec.repo_id, "strata-engine/Inkling-2-Mini-Strata")
        self.assertEqual(spec.revision, mod.DEFAULT_HF_REVISION)
        self.assertIsNone(spec.subpath)
        self.assertIsNone(spec.explicit_file)

    def test_parse_hf_spec_explicit_strata_blob_url(self) -> None:
        url = (
            "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/"
            "resolve/main/Inkling-2-Mini-Vision.strata"
        )
        spec = mod.parse_hf_spec(url)
        self.assertEqual(spec.repo_id, "strata-engine/Inkling-2-Mini-Strata")
        self.assertEqual(spec.revision, "main")
        self.assertEqual(spec.explicit_file, "Inkling-2-Mini-Vision.strata")

    def test_parse_hf_spec_other_repo_uses_main(self) -> None:
        spec = mod.parse_hf_spec("thinkingmachines/Inkling-2-Mini")
        self.assertEqual(spec.repo_id, "thinkingmachines/Inkling-2-Mini")
        self.assertEqual(spec.revision, "main")

    def test_resolve_hf_prefers_vision_v2_strata(self) -> None:
        entries = [
            {"type": "file", "path": "Inkling-2-Mini-Vision.strata", "size": 636_526_592},
            {
                "type": "file",
                "path": "Inkling-2-Mini-Vision-v2.strata",
                "size": 636_551_168,
                "lfs": {"oid": "34" * 32, "size": 636_551_168},
            },
            {"type": "file", "path": "LICENSE", "size": 100},
        ]
        spec = mod.parse_hf_spec("strata-engine/Inkling-2-Mini-Strata")
        res = mod.resolve_hf_inputs(spec, tree_fetcher=lambda *a, **kw: entries)
        self.assertEqual(res.mode, "strata")
        assert res.vision_strata is not None
        self.assertEqual(res.vision_strata.name, "Inkling-2-Mini-Vision-v2.strata")
        self.assertEqual(res.output_name, "Inkling-2-Mini-Vision-v2.strata")
        assert res.license_file is not None
        self.assertEqual(res.license_file.name, "LICENSE")

    def test_resolve_hf_safetensors_repo(self) -> None:
        entries = [
            {"type": "file", "path": "config.json", "size": 1200},
            {"type": "file", "path": "model.safetensors.index.json", "size": 5000},
            {"type": "file", "path": "model-00001-of-00002.safetensors", "size": 1000},
            {"type": "file", "path": "mtp.safetensors", "size": 500},
        ]
        spec = mod.parse_hf_spec("thinkingmachines/Inkling-2-Mini")
        res = mod.resolve_hf_inputs(spec, tree_fetcher=lambda *a, **kw: entries)
        self.assertEqual(res.mode, "safetensors")
        self.assertIsNone(res.vision_strata)
        assert res.config is not None
        self.assertEqual(res.config.name, "config.json")
        assert res.index_json is not None
        self.assertEqual([f.name for f in res.safetensors_files], ["model-00001-of-00002.safetensors"])

    @unittest.skipUnless(HAS_ZSTANDARD, "zstandard not installed")
    def test_pack_and_verify_16k_and_4k_from_local_safetensors(self) -> None:
        for layout in ("16k", "4k"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                src = _make_minimal_visual_dir(tmp / "hf", sharded=(layout == "16k"))
                out_dir = tmp / "dist"
                buf = io.StringIO()
                args = mod.build_parser().parse_args([
                    "--local-dir", str(src),
                    "--out-dir", str(out_dir),
                    "--layout", layout,
                ])
                rc = mod.run_package(args, out=buf)
                self.assertEqual(rc, 0)

                shard = out_dir / mod.DEFAULT_VISION_FILENAME
                sha_file = out_dir / (mod.DEFAULT_VISION_FILENAME + ".sha256")
                self.assertTrue(shard.is_file())
                self.assertTrue(sha_file.is_file())

                info = mod.verify_vision_strata(shard, verify_hashes=True)
                self.assertEqual(info.layout, layout)
                self.assertEqual(info.profile, mod.STRATA_PROFILE_VISION_SHARD)
                self.assertEqual(info.arch, "inkling2_vision")
                self.assertEqual(info.tensor_count, 8)
                self.assertEqual(info.layers, 1)
                self.assertEqual(info.hidden, 16)
                self.assertEqual(info.out_hidden, 32)
                self.assertEqual(info.dtypes, frozenset({"BF16", "F32"}))

                # --verify CLI path
                vbuf = io.StringIO()
                vargs = mod.build_parser().parse_args(["--verify", str(shard)])
                self.assertEqual(mod.run_package(vargs, out=vbuf), 0)
                self.assertIn("Verified inkling2_vision", vbuf.getvalue())

    @unittest.skipUnless(HAS_ZSTANDARD, "zstandard not installed")
    def test_pack_with_zip_and_keep_work(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = _make_minimal_visual_dir(tmp / "hf", sharded=False)
            out_dir = tmp / "dist"
            buf = io.StringIO()
            args = mod.build_parser().parse_args([
                "--local-dir", str(src),
                "--out-dir", str(out_dir),
                "--zip",
                "--keep-work",
            ])
            self.assertEqual(mod.run_package(args, out=buf), 0)
            out_zip = out_dir / "Inkling-2-Mini-Vision-v2.zip"
            out_strata = out_dir / "Inkling-2-Mini-Vision-v2.strata"
            self.assertTrue(out_zip.is_file())
            self.assertTrue(out_strata.is_file())
            self.assertTrue((out_dir / "Inkling-2-Mini-Vision-v2.zip.sha256").is_file())
            self.assertTrue((out_dir / "Inkling-2-Mini-Vision-v2.strata.sha256").is_file())
            with zipfile.ZipFile(out_zip) as zf:
                self.assertEqual(sorted(zf.namelist()), ["Inkling-2-Mini-Vision-v2.strata", "LICENSE"])

    def test_verify_rejects_gguf_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "mmproj-Inkling-2-Mini-F16.gguf"
            fake.write_bytes(b"GGUF" + b"\x00" * 8192)
            with self.assertRaises(mod.PackageError) as ctx:
                mod.verify_vision_strata(fake)
            self.assertIn("Invalid .strata magic", str(ctx.exception))

    @unittest.skipUnless(HAS_ZSTANDARD, "zstandard not installed")
    def test_verify_detects_corrupted_section1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = _make_minimal_visual_dir(tmp / "hf", sharded=False)
            shard = tmp / "vis.strata"
            mod.pack_vision_strata_from_safetensors(
                [src / "model.safetensors"], src / "config.json", shard, layout="16k", out=io.StringIO()
            )
            data = bytearray(shard.read_bytes())
            # Flip a byte inside Section 1 (starts at 32 KiB for this tiny 16 KiB-aligned shard)
            data[mod.STRATA_PAGE_16K * 2] ^= 0xFF
            shard.write_bytes(data)
            with self.assertRaises(mod.PackageError) as ctx:
                mod.verify_vision_strata(shard, verify_hashes=True)
            self.assertIn("Section 1 SHA-256 mismatch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
