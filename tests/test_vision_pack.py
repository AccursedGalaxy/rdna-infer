"""Offline unit tests for Qwen3-VL / Qwen3.5 / Qwen4 mmproj packing."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class VisionPackTests(unittest.TestCase):
    def _make_reader(self, n_layers=2, hidden=64, ffn=128, n_heads=4, patch=16, proj_dim=128):
        meta = {
            "general.architecture": "clip",
            "clip.vision.projector_type": "qwen3vl_merger",
            "clip.vision.block_count": n_layers,
            "clip.vision.embedding_length": hidden,
            "clip.vision.feed_forward_length": ffn,
            "clip.vision.attention.head_count": n_heads,
            "clip.vision.attention.head_dim": hidden // n_heads,
            "clip.vision.patch_size": patch,
            "clip.vision.spatial_merge_size": 2,
            "clip.vision.projection_dim": proj_dim,
            "clip.vision.attention.layer_norm_epsilon": 1e-6,
            "clip.vision.image_mean": [0.5, 0.5, 0.5],
            "clip.vision.image_std": [0.5, 0.5, 0.5],
            "clip.vision.image_min_pixels": 65536,
            "clip.vision.image_max_pixels": 1003520,
        }
        fields = {k: SimpleNamespace(contents=lambda x=v: x) for k, v in meta.items()}
        tensors = []

        def add_f32(name, arr):
            arr = np.ascontiguousarray(arr, dtype="<f4")
            tensors.append(SimpleNamespace(name=name, shape=arr.shape[::-1], data=arr.view("u1"), tensor_type=0))

        def add_f16(name, arr):
            arr = np.ascontiguousarray(arr, dtype="<f2")
            tensors.append(SimpleNamespace(name=name, shape=arr.shape[::-1], data=arr.view("u1"), tensor_type=1))

        p0 = np.full((hidden, 3 * patch * patch), 0.25, dtype="<f4")
        p1 = np.full((hidden, 3 * patch * patch), 0.75, dtype="<f4")
        add_f32("v.patch_embd.weight", p0)
        add_f32("v.patch_embd.weight.1", p1)
        add_f32("v.patch_embd.bias", np.zeros(hidden, dtype="<f4"))
        add_f32("v.position_embd.weight", np.ones((16, hidden), dtype="<f4"))
        for l in range(n_layers):
            p = f"v.blk.{l}."
            add_f32(p + "ln1.weight", np.ones(hidden, dtype="<f4"))
            add_f32(p + "ln1.bias", np.zeros(hidden, dtype="<f4"))
            add_f16(p + "attn_qkv.weight", np.ones((3 * hidden, hidden), dtype="<f2"))
            add_f32(p + "attn_qkv.bias", np.zeros(3 * hidden, dtype="<f4"))
            add_f16(p + "attn_out.weight", np.ones((hidden, hidden), dtype="<f2"))
            add_f32(p + "attn_out.bias", np.zeros(hidden, dtype="<f4"))
            add_f32(p + "ln2.weight", np.ones(hidden, dtype="<f4"))
            add_f32(p + "ln2.bias", np.zeros(hidden, dtype="<f4"))
            add_f16(p + "ffn_up.weight", np.ones((ffn, hidden), dtype="<f2"))
            add_f32(p + "ffn_up.bias", np.zeros(ffn, dtype="<f4"))
            add_f16(p + "ffn_down.weight", np.ones((hidden, ffn), dtype="<f2"))
            add_f32(p + "ffn_down.bias", np.zeros(hidden, dtype="<f4"))
        add_f32("v.post_ln.weight", np.ones(hidden, dtype="<f4"))
        add_f32("v.post_ln.bias", np.zeros(hidden, dtype="<f4"))
        add_f16("mm.0.weight", np.ones((4 * hidden, 4 * hidden), dtype="<f2"))
        add_f32("mm.0.bias", np.zeros(4 * hidden, dtype="<f4"))
        add_f16("mm.2.weight", np.ones((proj_dim, 4 * hidden), dtype="<f2"))
        add_f32("mm.2.bias", np.zeros(proj_dim, dtype="<f4"))
        return SimpleNamespace(fields=fields, tensors=tensors)

    def test_pack_verify_and_manifest_update(self):
        from tools.pack_slab import vision_pack

        reader = self._make_reader()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = out / "manifest.json"
            manifest.write_text(json.dumps({"format_version": 1, "arch": "qwen35moe"}) + "\n", encoding="utf-8")

            params = vision_pack(reader, out, verify_only=False)
            self.assertEqual(params["projector_type"], "qwen3vl_merger")
            self.assertEqual(params["block_count"], 2)
            self.assertEqual(params["position_embd_count"], 16)
            self.assertTrue((out / "vision.slab").is_file())
            self.assertTrue((out / "vision.tsv").is_file())

            # Verify pre-summed still-image patch kernel equals 0.25 + 0.75 = 1.0.
            tsv = (out / "vision.tsv").read_text(encoding="utf-8").splitlines()
            first = tsv[0].split()
            self.assertEqual(first[0], "v.patch_embd_still.weight")
            off, size = int(first[2]), int(first[3])
            self.assertEqual(off % 4096, 0)
            slab = (out / "vision.slab").read_bytes()
            vals = np.frombuffer(slab[off:off + size], dtype="<f4")
            self.assertTrue(np.allclose(vals, 1.0))

            # Verify all offsets are 4 KiB-aligned.
            for line in tsv:
                self.assertEqual(int(line.split()[2]) % 4096, 0)

            # Verify round-trip check succeeds and manifest.json was updated.
            vision_pack(reader, out, verify_only=True)
            updated = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(updated["vision_index"], "vision.tsv")
            self.assertEqual(updated["vision_params"]["patch_size"], 16)


if __name__ == "__main__":
    unittest.main()
