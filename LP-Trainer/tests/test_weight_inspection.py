import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError, sha256
from lp_trainer.weight_tools import inspect_adapter
from lp_trainer.weight_tools.headers import header

MOSS = "moss_image_base"
PROFILE = {"dim": 32, "num_layers": 2, "ffn_dim": 48}
Q = "layers.0.proj.q"


def lora(prefix=Q, cols=32, rows=32, rank=2, alpha=1.):
    state = {prefix + ".lora_A.weight": np.ones((rank, cols), "f2"),
             prefix + ".lora_B.weight": np.full((rows, rank), -1, "f2")}
    if alpha is not None:
        state[prefix + ".alpha"] = np.array(alpha, "f4")
    return state


class InspectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.file = self.root / "probe.safetensors"

    def check(self, entries, meta=None, target=MOSS):
        save_file(entries, self.file, metadata=meta)
        return inspect_adapter(self.file, target, transformer=PROFILE if target == MOSS else None)

    def test_infer_supported_profiles_and_roundtrip_key_families(self):
        for key, model in REGISTRY.models.items():
            with self.subTest(key=key):
                prefix, dims = next(iter(model.reference_shapes().items()))
                name = "base_model.model." + prefix
                raw = self.check(lora(name, *dims), {"base_model": key, "ema": "false"}, "")
                r = raw.report
                self.assertEqual(r["model"]["inferred"], key)
                self.assertTrue(r["compatible"])
                self.assertEqual(r["comfy"], 0)
                self.assertEqual(r["status"], "review")
                self.assertEqual(r["layers"][0]["rank"], 2)
                self.assertEqual(r["layers"][0]["alpha"], 1.)
                data = self.file.read_bytes()
                for mode in raw.plans:
                    out = self.root / (key + mode + ".safetensors")
                    result = raw.convert(self.file, out, mode, r["sha256"])
                    self.assertEqual(result["sha256"], sha256(out))
                    reread = inspect_adapter(out)
                    self.assertEqual(reread.report["comfy"], 1)
                    self.assertEqual(reread.report["status"], "match")
                    self.assertEqual(reread.info.metadata, raw.info.metadata)
                    self.assertEqual(out.read_bytes()[reread.info.offset:], data[raw.info.offset:])
                    with self.assertRaises(UserError):
                        raw.convert(self.file, out, mode, r["sha256"])
                self.assertEqual(self.file.read_bytes(), data)

    def test_ambiguous_base_and_sft_not_silently_identified(self):
        r = self.check(lora(Q, 3072, 3072), target="").report
        self.assertEqual(r["model"]["basis"], "family")
        self.assertTrue(r["model"]["family_only"])
        self.assertEqual(r["model"]["inferred"], "")
        self.assertEqual(r["status"], "review")
        other = self.check(lora(Q, 3072, 3072), {"base_model": "moss_image_base"}, "moss_image_sft")
        self.assertTrue(other.report["compatible"])
        self.assertEqual(other.report["status"], "review")
        self.assertTrue(any("版本不同" in n for n in other.report["notes"]))
        incompatible = self.check(lora(), {"architecture": "anima"})
        self.assertFalse(incompatible.report["compatible"])
        self.assertFalse(incompatible.plans)

    def test_lokr_full_and_factorized(self):
        weight = {Q + ".lokr_w1": np.ones((4, 4), "f4"), Q + ".alpha": np.array([1.], "f4")}
        for parts, rank in (({"lokr_w2": (8, 8)}, 0), ({"lokr_w2_a": (8, 2), "lokr_w2_b": (2, 8)}, 2)):
            r = self.check({**weight, **{Q + "." + k: np.ones(v, "f2") for k, v in parts.items()}}).report
            self.assertEqual(r["adapter"], "lokr")
            self.assertTrue(r["compatible"])
            layer = r["layers"][0]
            self.assertEqual((layer["rank"], layer["factor"], layer["shape"]), (rank, 4, (32, 32)))
            self.assertEqual(layer["dtypes"], ["F16", "F32"])

    def test_no_unsafe_or_partial_conversion(self):
        for state in (
            {Q + ".lora_A.weight": np.ones((2, 32), "f4")},
            {**lora(), Q + ".lora_B.weight": np.ones((32, 4), "f4")},
            lora(Q, rows=64),
            lora(Q, alpha=float("nan")),
            {**lora(), Q + ".dora_scale": np.ones(1, "f2")},
            {**lora(), **lora("diffusion_model." + Q)},
            {**lora(), Q + ".lora_up.weight": np.ones((32, 2), "f2")},
            {Q + ".lokr_w1": np.ones((4, 4), "f2")},
            {"unrelated.weight": np.ones(1, "f2")},
        ):
            with self.subTest(entries=list(state)):
                c = self.check(state)
                self.assertFalse(c.plans)
                self.assertFalse(c.report["compatible"])
                json.dumps(c.report, allow_nan=False)
        missing = self.check(lora(alpha=None))
        self.assertNotIn("engine", missing.plans)
        self.assertIsNone(missing.report["layers"][0]["alpha"])
        self.assertTrue(any("Alpha" in n for n in missing.report["notes"]))

    def test_headers_and_replaced_source(self):
        for data in (b"not a safetensors file", b"", b"\x00" * 26):
            self.file.write_bytes(data)
            with self.assertRaises(UserError):
                header(self.file)
        plan = self.check(lora())
        dest = self.root / "new.safetensors"
        with self.assertRaises(UserError):
            plan.convert(self.file, dest, "comfy", "old")
        changed = bytearray(self.file.read_bytes())
        changed[-1] ^= 1
        self.file.write_bytes(changed)
        with self.assertRaisesRegex(UserError, "源文件内容"):
            plan.convert(self.file, dest, "comfy", plan.report["sha256"])
        self.assertEqual(list(self.root.iterdir()), [self.file])

    def test_external_metadata_is_not_guessed_or_rewritten(self):
        minimum = self.check(lora("base_model.model." + Q, alpha=1e-6))
        self.assertIn("engine", minimum.plans)
        self.assertNotIn("engine", self.check(lora("base_model.model." + Q, rank=33)).plans)
        names = lora("base_model.model." + Q, 3072, 3072)
        version = {"ss_base_model_version": "MOSS-Image SFT"}
        report = self.check(names, version, "").report
        self.assertEqual(report["model"]["inferred"], "moss_image_sft")
        conflict = self.check(names, {**version, "base_model": MOSS}, "")
        self.assertFalse(conflict.plans)
        self.assertTrue(any("冲突" in message for message in conflict.report["errors"]))
        for meta in ({"network_type": "external_type"}, {"adapter_revision": "999"}):
            analysis = self.check(names, {**version, **meta}, "")
            self.assertNotIn("engine", analysis.plans)
            self.assertIn("comfy", analysis.plans)
            self.assertEqual(analysis.report["status"], "review")

    def test_local_dit_without_tokenizer_encoder_or_vae(self):
        try:
            from lp_service.resources import Roots
            from lp_service.weight_inspection import _local
        except ImportError:
            self.skipTest("lp-trainer[service] only")
        # Keep Windows temporary 8.3 aliases, which config parsing expands.
        with tempfile.TemporaryDirectory() as home:
            model = Path(home) / "partial"
            folder = model / "transformer"
            folder.mkdir(parents=True)
            roots = Roots(Path(home) / "local")
            ref = roots.add("models", model)
            config = {**PROFILE, "_class_name": "MOSSImageTransformer", "latent_channels": 8, "text_dim": 32}
            (folder / "config.json").write_text(json.dumps(config))
            fields = {"video_embedder": (32, 8), "text_embedder.proj": (32, 32)}
            for i in range(2):
                for key, shape in (("qkv", (96, 32)), ("o", (32, 32)), ("ffn_down", (32, 48)),
                                   ("ffn_up_gate", (96, 32))):
                    fields[f"layers.{i}.proj.{key}"] = shape
            save_file({k+".weight": np.zeros(shape, "f2") for k, shape in fields.items()},
                      folder / "model.safetensors")
            with (patch("socket.socket.connect", side_effect=AssertionError("network")),
                  patch("lp_trainer.models.discovery._tokenizer_files", side_effect=AssertionError("tokenizer"))):
                base, part = _local(roots, {"components.base_model": MOSS, "model.root": ref,
                                            "model.vae": "@removed/vae.safetensors"})
            self.assertEqual(base.id, MOSS)
            self.assertEqual(part["config"], config)
            self.assertTrue(self.check(lora()).report["compatible"])

    def test_local_shards_use_the_same_index_checks_as_training(self):
        split = self.root / "model-00001-of-00001.safetensors"
        save_file({"actual": np.ones(1, "f2")}, split)
        index = self.root / "model.safetensors.index.json"
        for key in ("anima", "krea2"):
            model = REGISTRY.get(key)
            with self.subTest(model=key), patch(f"lp_trainer.components.{key}.assets.inspect",
                                               return_value={}) as inspect:
                index.write_text(json.dumps({"weight_map": {"other": split.name}}))
                with self.assertRaisesRegex(UserError, "索引"):
                    model.inspect_transformer([split, index])
                inspect.assert_not_called()
                index.write_text(json.dumps({"weight_map": {"actual": split.name}}))
                model.inspect_transformer([split, index])
                inspect.assert_called_once_with("transformer", [split])

    def test_service_grants_revision_and_no_clobber(self):
        try:
            from lp_service.errors import Problem
            from lp_service.resources import Roots
            from lp_service.store import Store
            from lp_service.weight_inspection import analyze, convert
        except ImportError:
            self.skipTest("lp-trainer[service] only")
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["weight_inspection"]
        home = self.root / "home"
        roots = Roots(home)
        store = Store(home)
        src, out = self.root / "external", self.root / "my-weights"
        src.mkdir()
        out.mkdir()
        self.file = src / "probe.safetensors"
        self.check(lora("base_model.model." + Q, 3072, 3072), {"base_model": MOSS}, "")
        ref, dest = roots.add("models", src), roots.add("output", out)
        body = {k: v.replace("@models", ref) for k, v in contract["example"].items()}
        with self.assertRaises(Problem):
            analyze(store, roots, {"ref": str(self.file)})
        with self.assertRaises(Problem):
            analyze(store, roots, {**body, "run_id": "r", "asset": "a"})
        with patch("lp_service.weight_inspection._local", side_effect=AssertionError):
            _, original = analyze(store, roots, body)
        self.assertEqual(set(original.plans), set(contract["formats"]))
        self.assertIn(original.report["status"], contract["status"])
        save = dict(body, destination=dest, name="新权重", format="comfy", signature=original.report["signature"])
        for change in ({"name": "../outside"}, {"signature": "stale"}, {"destination": ref},
                       {"format": "invalid"}, {"reference": "krea2"}):
            with self.assertRaises((UserError, Problem)):
                convert(store, roots, {**save, **change})
        self.assertFalse(list(out.iterdir()))
        result = convert(store, roots, save)
        self.assertEqual(sha256(out / "新权重.safetensors"), result["sha256"])
        with self.assertRaises(Problem):
            convert(store, roots, save)
        self.file.write_bytes((out / "新权重.safetensors").read_bytes())
        with self.assertRaisesRegex(Problem, "发生变化"):
            convert(store, roots, {**save, "name": "another"})
        self.assertEqual(len(list(out.iterdir())), 1)
