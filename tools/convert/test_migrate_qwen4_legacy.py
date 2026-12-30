"""Synthetic, CPU-only coverage for the legacy Qwen4 Basalt-pack migration."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import migrate_qwen4_legacy as M  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from verify_pack import parse_index  # noqa: E402


def fixture(path: pathlib.Path, *, block_count=41, include_mtp=True, tensor_offset=0, tensor_bytes=4,
            tensor_shape=None, dense_offset=0, include_index_draft=False, ambiguous_index_draft=False,
            include_nextn_marker=True, draft_section=None, conversion_draft_name=None, layer_array_count=41,
            include_nextn_field=True, nextn_value=1, expert_count=1, mtp_value=None):
    main_names = [f"blk.{layer}.attn_norm.weight" for layer in range(40)]
    generic_draft_name = "blk.40.attn_norm.weight"
    marked_draft_name = "blk.40.nextn.attn_norm.weight"
    draft_names = [generic_draft_name] + ([marked_draft_name] if include_nextn_marker else [])
    dense_names = main_names + draft_names
    index_draft_name = generic_draft_name if ambiguous_index_draft else marked_draft_name
    index_names = main_names + ([index_draft_name] if include_index_draft else [])
    index = ["# dense index v3", f"# align 64 pool 0 tensors {len(index_names)}"]
    for name in index_names:
        row = [name, "0", "0", str(dense_offset if name == index_draft_name else 0), "0", "0", "0",
               "1", "0", "8", "0", "32"] + ["0"] * 7
        index.append(" ".join(row))

    expert_bytes = bytes(range(160))
    layout = ["# experts v5: layer gu_type d_type offset blob_bytes (n_expert 1, total 160)"]
    layout += [f"{layer} 0 0 {layer * 4} 4" for layer in range(40)]
    tensors = {
        name: {"type": "F32", "type_id": 0, "shape": [1] if tensor_shape is None else tensor_shape,
               "bytes": tensor_bytes, "offset": tensor_offset if name == generic_draft_name else 0,
               **({"section": draft_section} if draft_section and name in draft_names else {})}
        for name in dense_names
    }
    conversions = [] if conversion_draft_name is None else [{"name": conversion_draft_name}]
    meta = {
        "format": 2,
        "arch": "qwen4exp",
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": block_count,
            **({"qwen4exp.nextn_predict_layers": nextn_value} if include_nextn_field else {}),
            "qwen4exp.expert_count": expert_count,
            "qwen4exp.attention.recurrent_layers": [True] * layer_array_count,
            "qwen4exp.attention.compress_ratios": [0] * layer_array_count,
        },
        "tensors": tensors,
        "conversions": {"compat_bf16": False, "tensors": conversions},
        "mtp": {"source": "checkpoint", "expert_format": "q2_0"} if mtp_value is None else mtp_value,
    }

    writer = ModelWriter(str(path))
    writer.add_bytes("dense", b"")
    writer.add_bytes("dense.index", ("\n".join(index) + "\n").encode())
    writer.add_bytes("experts", expert_bytes)
    writer.add_bytes("experts.layout", ("\n".join(layout) + "\n").encode())
    writer.add_bytes("gguf", b"GGUF")
    if include_mtp:
        writer.add_bytes("mtp/dense", b"draft-dense-1234")
        writer.add_bytes("mtp/dense.index", b"fc_embedding.weight bf16 1 4 0 8\n")
        writer.add_bytes("mtp/experts", b"draft-experts")
    writer.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode())
    writer.close()
    return ModelFile(str(path))


class MigrateQwen4LegacyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_migrates_41_to_40_preserving_input_and_mtp_bytes(self):
        source, output = self.root / "legacy.basalt", self.root / "normalized.basalt"
        before = fixture(source)
        source_hash = hashlib.sha256(source.read_bytes()).digest()
        M.migrate(source, output)
        after = ModelFile(str(output))

        self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), source_hash)
        self.assertEqual(set(before.names()), set(after.names()))
        for name in before.names():
            if name not in ("meta", "dense.index"):
                self.assertEqual(before.sections[name][2], after.sections[name][2], name)
        for name in ("mtp/dense", "mtp/dense.index", "mtp/experts"):
            self.assertEqual(before.read(name), after.read(name), name)

        meta = json.loads(after.read("meta"))
        kv = meta["gguf_kv"]
        self.assertEqual(kv["qwen4exp.block_count"], 40)
        self.assertNotIn("qwen4exp.nextn_predict_layers", kv)
        self.assertEqual(len(kv["qwen4exp.attention.recurrent_layers"]), 40)
        self.assertEqual(len(kv["qwen4exp.attention.compress_ratios"]), 40)
        self.assertNotIn("blk.40.attn_norm.weight", meta["tensors"])
        self.assertNotIn("blk.40.nextn.attn_norm.weight", meta["tensors"])
        index_rows = parse_index(after.read("dense.index"))
        self.assertEqual(len(index_rows), 40)
        self.assertFalse(any(name.startswith("blk.40.") for name in index_rows))
        self.assertTrue(all(after.section(name)[0] % M.SECTION_ALIGN == 0 for name in after.names()))
        self.assertTrue(all(after.verify(name) for name in after.names()))

    def test_ple_arrays_are_not_layer_arrays(self):
        values = list(range(41))
        kv = {"qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1,
              "qwen4exp.ple.heads": values, "qwen4exp.attention.compress_ratios": values}
        result = M.ARCH.trim_nextn_metadata(kv, 41, 1)
        self.assertEqual(result["qwen4exp.ple.heads"], values)
        self.assertEqual(result["qwen4exp.attention.compress_ratios"], values[:40])
        self.assertEqual(result["qwen4exp.block_count"], 40)

    def test_removes_trailing_directory_entry(self):
        source, output = self.root / "indexed-draft.basalt", self.root / "out.basalt"
        fixture(source, include_index_draft=True)
        M.migrate(source, output)
        rows = parse_index(ModelFile(str(output)).read("dense.index"))
        self.assertEqual(len(rows), 40)
        self.assertFalse(any(name.startswith("blk.40.") for name in rows))

    def test_accepts_missing_nextn_count_when_independent_draft_evidence_is_complete(self):
        source, output = self.root / "implicit-nextn.basalt", self.root / "out.basalt"
        fixture(source, include_nextn_field=False)
        M.migrate(source, output)
        meta = json.loads(ModelFile(str(output)).read("meta"))
        self.assertEqual(meta["gguf_kv"]["qwen4exp.block_count"], 40)
        self.assertNotIn("qwen4exp.nextn_predict_layers", meta["gguf_kv"])

    def test_rejects_ambiguous_trailing_dense_index_row(self):
        source, output = self.root / "ambiguous-index.basalt", self.root / "out.basalt"
        fixture(source, include_index_draft=True, ambiguous_index_draft=True)
        with self.assertRaisesRegex(M.MigrationError, "dense.index records lack an explicit"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_unmarked_trailing_tensor_records(self):
        source, output = self.root / "unmarked-draft.basalt", self.root / "out.basalt"
        fixture(source, include_nextn_marker=False)
        with self.assertRaisesRegex(M.MigrationError, "no explicit blk.40.nextn draft marker"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_ambiguous_block40_section_and_conversion_records(self):
        source, output = self.root / "mtp-block40.basalt", self.root / "out.basalt"
        fixture(source, draft_section="mtp/dense")
        with self.assertRaisesRegex(M.MigrationError, "not the source gguf section"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

        source, output = self.root / "unmatched-conversion.basalt", self.root / "conversion-out.basalt"
        fixture(source, conversion_draft_name="blk.40.unmatched.weight")
        with self.assertRaisesRegex(M.MigrationError, "has no matching meta.tensors entry"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_mismatched_block_count(self):
        source, output = self.root / "wrong-count.basalt", self.root / "out.basalt"
        fixture(source, block_count=42)
        with self.assertRaisesRegex(M.MigrationError, "expected the legacy count 41"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_incomplete_per_layer_metadata(self):
        source, output = self.root / "wrong-array.basalt", self.root / "out.basalt"
        fixture(source, layer_array_count=40)
        with self.assertRaisesRegex(M.MigrationError, "one value for each"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_missing_mtp_section(self):
        source, output = self.root / "no-mtp.basalt", self.root / "out.basalt"
        fixture(source, include_mtp=False)
        with self.assertRaisesRegex(M.MigrationError, "MTP payload is incomplete"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_malformed_mtp_metadata(self):
        source, output = self.root / "bad-mtp-metadata.basalt", self.root / "out.basalt"
        fixture(source, mtp_value=["checkpoint"])
        with self.assertRaisesRegex(M.MigrationError, "meta.mtp must be an object"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_fractional_and_boolean_integer_metadata(self):
        cases = (
            ("fractional_block_count", {"block_count": 41.5}, "qwen4exp.block_count must be an integer"),
            ("boolean_block_count", {"block_count": True}, "qwen4exp.block_count must be an integer"),
            ("fractional_nextn_count", {"nextn_value": 1.5}, "qwen4exp.nextn_predict_layers must be an integer"),
            ("boolean_nextn_count", {"nextn_value": True}, "qwen4exp.nextn_predict_layers must be an integer"),
            ("null_nextn_count", {"nextn_value": None}, "qwen4exp.nextn_predict_layers must be an integer"),
            ("fractional_expert_count", {"expert_count": 1.5}, "qwen4exp.expert_count must be an integer"),
            ("boolean_expert_count", {"expert_count": True}, "qwen4exp.expert_count must be an integer"),
            ("fractional_tensor_offset", {"tensor_offset": 0.5}, r"meta.tensors\['blk.40.attn_norm.weight'\]\.offset must be an integer"),
            ("boolean_tensor_offset", {"tensor_offset": True}, r"meta.tensors\['blk.40.attn_norm.weight'\]\.offset must be an integer"),
            ("fractional_tensor_bytes", {"tensor_bytes": 4.5}, r"meta.tensors\['blk.0.attn_norm.weight'\]\.bytes must be an integer"),
            ("boolean_tensor_shape", {"tensor_shape": [True]}, r"meta.tensors\['blk.0.attn_norm.weight'\]\.shape\[0\] must be an integer"),
            ("fractional_tensor_shape", {"tensor_shape": [1.5]}, r"meta.tensors\['blk.0.attn_norm.weight'\]\.shape\[0\] must be an integer"),
        )
        for name, arguments, message in cases:
            with self.subTest(name=name):
                source, output = self.root / f"{name}.basalt", self.root / f"{name}-out.basalt"
                fixture(source, **arguments)
                with self.assertRaisesRegex(M.MigrationError, message):
                    M.migrate(source, output)
                self.assertFalse(output.exists())

    def test_rejects_corrupt_dense_offset(self):
        source, output = self.root / "bad-offset.basalt", self.root / "out.basalt"
        fixture(source, dense_offset=9, include_index_draft=True)
        with self.assertRaisesRegex(M.MigrationError, "outside the dense section"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_corrupt_metadata_tensor_range(self):
        source, output = self.root / "bad-tensor.basalt", self.root / "out.basalt"
        fixture(source, tensor_offset=8)
        with self.assertRaisesRegex(M.MigrationError, "invalid shape.*range"):
            M.migrate(source, output)
        self.assertFalse(output.exists())

    def test_rejects_source_alias_and_existing_output(self):
        source = self.root / "legacy.basalt"
        fixture(source)
        with self.assertRaisesRegex(M.MigrationError, "resolves to the input"):
            M.migrate(source, source)

        output = self.root / "existing.basalt"
        output.write_bytes(b"keep me")
        with self.assertRaisesRegex(M.MigrationError, "will not be overwritten"):
            M.migrate(source, output)
        self.assertEqual(output.read_bytes(), b"keep me")


if __name__ == "__main__":
    unittest.main()
