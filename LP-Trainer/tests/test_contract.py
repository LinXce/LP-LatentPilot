"""Compatibility must depend on the recorded computation, not a package release number."""

import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.checkpoint import inspect_state, verify_identity
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json, sha256, write_json
from lp_trainer.methods.parameters import restore_parameters
from lp_trainer.run import prepare, reopen
from lp_trainer.validation import preflight
from tests.fixtures import tiny_pipeline


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name).resolve()
        cls.path = tiny_pipeline(cls.root)
        # These compatibility tests exercise AdamW's two moments and step counter.
        text = cls.path.read_text(encoding="utf8")
        cls.path.write_text(text.replace("[training]", '[training]\noptimizer = "adamw"'), encoding="utf8")

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def fit(self, state=None):
        cfg = config.load(self.path)
        if state:
            cfg["resume"]["state"] = str(state)
        run = prepare(cfg)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        return run

    def modify_state(self, saved, mutate):
        state = read_json(saved / "state.json")
        manifest = read_json(saved / "manifest.json")
        mutate(state["identity"], manifest)
        write_json(saved / "state.json", state)
        manifest["files"]["state.json"] = {"size": (saved / "state.json").stat().st_size,
                                           "sha256": sha256(saved / "state.json")}
        write_json(saved / "manifest.json", manifest)

    def assert_equal_trajectory(self, a, b):
        end = Path("checkpoints/step_00000004")
        for sub in ("trainable.safetensors", "optimizer/adamw.safetensors", "rng/streams.safetensors"):
            left, right = (load_file(r.directory / end / sub) for r in (a, b))
            self.assertEqual(left.keys(), right.keys())
            for key, value in left.items():
                self.assertTrue(torch.equal(value, right[key]), key)

    def test_different_projections_per_block_are_preserved_in_weights(self):
        source = self.path.read_text(encoding="utf8")
        self.path = self.root / "layer-scopes.toml"
        group_config = """
block_ranks = [2, 6]
[[lora.groups]]
blocks = [0]
targets = "ffn"
[[lora.groups]]
blocks = [1]
targets = "attention"
"""
        self.path.write_text(source.replace("[training]", group_config + "[training]"), encoding="utf8")
        run = self.fit()
        export = load_file(run.directory / "exports/same.safetensors")
        scopes = {0: ("ffn_down", "ffn_up_gate"), 1: ("q", "k", "v", "o")}
        expected = {f"layers.{i}.proj.{name}" for i, names in scopes.items() for name in names}
        suffix = ".lora_down.weight"
        self.assertEqual({k.removesuffix(suffix) for k in export if k.endswith(suffix)}, expected)
        for layer, names in scopes.items():
            for name in names:
                prefix = f"layers.{layer}.proj.{name}."
                self.assertEqual(export[prefix + "lora_down.weight"].shape[0], (2, 6)[layer])
                self.assertEqual(export[prefix + "lora_up.weight"].shape[1], (2, 6)[layer])
                self.assertEqual(export[prefix + "alpha"].item(), 4.)

    def test_block_ranks_survive_checkpoint_and_change_requires_a_new_run(self):
        source = self.path.read_text(encoding="utf8")
        self.path = self.root / "layer-ranks.toml"
        self.path.write_text(source.replace("[lora]", "[lora]\nblock_ranks = [2, 6]"), encoding="utf8")
        first = self.fit()
        saved = first.directory / "checkpoints/step_00000002"
        resumed = self.fit(saved)
        self.assert_equal_trajectory(first, resumed)
        for run in (first, resumed):
            export = load_file(run.directory / "exports/same.safetensors")
            for layer, rank in enumerate((2, 6)):
                prefix = f"layers.{layer}.proj.q."
                self.assertEqual(export[prefix + "lora_down.weight"].shape[0], rank)
                self.assertEqual(export[prefix + "lora_up.weight"].shape[1], rank)
                self.assertEqual(export[prefix + "alpha"].item(), 4.)
        cfg = config.load(self.path)
        cfg["resume"]["state"] = str(saved)
        cfg["lora"]["block_ranks"] = [6, 2]
        with self.assertRaisesRegex(UserError, "settings"):
            preflight(cfg)

    def test_implicit_optimizer_keeps_adamw_state_across_default_change(self):
        import tomllib

        first = self.fit()
        saved = first.directory / "checkpoints/step_00000002"
        raw = tomllib.loads(self.path.read_text(encoding="utf8"))
        raw["training"].pop("optimizer")
        self.assertEqual(config.parse(raw, self.root)["training"]["optimizer"], "muon")
        raw["resume"] = {"state": str(saved)}
        resumed = config.parse(raw, self.root)
        self.assertEqual(resumed["training"]["optimizer"], "adamw")
        self.assertEqual(resumed, {**config.load(self.path), "resume": resumed["resume"]})
        preflight(resumed)
        raw["training"]["optimizer"] = "muon"
        explicit = config.parse(raw, self.root)
        self.assertEqual(explicit["training"]["optimizer"], "muon")
        with self.assertRaises(UserError):
            preflight(explicit)

    def test_package_version_is_provenance_but_contract_is_strict(self):
        first = self.fit()
        saved = first.directory / "checkpoints/step_00000002"
        self.modify_state(saved, lambda identity, meta: identity.update(version="0.1.0.dev4"))
        resumed = self.fit(saved)
        self.assert_equal_trajectory(first, resumed)
        self.assertEqual(read_json(resumed.directory / "training.started")["start_step"], 2)
        for section in ("schema", "model", "adapter"):
            for revision in (2, True, 0, "", None):
                identity = copy.deepcopy(first.identity)
                identity["contract"][section] = revision
                with self.subTest(section, revision=revision), self.assertRaisesRegex(UserError, "contract"):
                    verify_identity(identity, first.identity)
        for field in ("adapter", "base_model", "contract", "components", "environment", "settings", "data"):
            changed = {k: v for k, v in first.identity.items() if k != field}
            with self.subTest(field), self.assertRaises(UserError):
                verify_identity(changed, first.identity)

    def test_channel_file_only_needed_for_new_training(self):
        import tomllib

        from lp_trainer.recovery import recover_exports
        from lp_trainer.report import summarize_run

        file = self.root / "manual.safetensors"
        raw = tomllib.loads(self.path.read_text(encoding="utf8"))
        raw["lora"].update(targets="custom", blocks=[0], projections=["q"],
                           down_init="weight_svd", svd_drop_loud=1, channel_stats=file.name)
        save_file({"layers.0.proj.q": torch.arange(32).to(torch.bfloat16)}, file)

        def fit():
            run = prepare(config.parse(raw, self.root))
            for kind in ("latents", "text"):
                with run.stage("cache-" + kind):
                    self.assertEqual(encode(run, kind), 0)
            with run.stage("train"):
                self.assertEqual(train(run), 0)
            return run

        first = fit()
        saved = first.directory / "checkpoints/step_00000002"
        file.unlink()
        with self.assertRaisesRegex(UserError, "channel_stats"):
            config.parse(raw, self.root)
        summary = summarize_run(first.directory)
        self.assertEqual(summary["integrity"], "verified", summary)
        self.assertTrue(recover_exports(saved, self.root / "recovered-svd")["exports"])
        raw["resume"] = {"state": str(saved)}
        self.assert_equal_trajectory(first, fit())

    def test_upgraded_drafts_add_only_fields_supported_by_the_current_family(self):
        from lp_trainer.identity import snapshot_defaults

        for model in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            original = {"components": {"base_model": model, "adapter": "lora"},
                        "lora": {"rank": 4}, "runtime": {}}
            migrated = snapshot_defaults(original)
            self.assertEqual(migrated["lora"]["rank"], 4)
            self.assertIn("down_init", migrated["lora"])
            self.assertEqual("mod_rank" in migrated["lora"], model.startswith("moss"))
            self.assertEqual("mod_alpha" in migrated["lora"], model.startswith("moss"))
            self.assertEqual(original["lora"], {"rank": 4})

    def test_reopen_031_with_explicit_opt_in_defaults_preserves_snapshot(self):
        from lp_trainer.identity import OPTIONAL_DEFAULTS

        first = prepare(config.load(self.path))
        source = first.directory / "resolved.json"
        snapshot = read_json(source)
        snapshot["engine_version"] = snapshot["identity"]["version"] = "0.3.1.dev1"
        snapshot.pop("adapter_sources", None)
        original = snapshot["config"]
        for section, additions in OPTIONAL_DEFAULTS.items():
            for option in additions:
                original.get(section, {}).pop(option, None)
        write_json(source, snapshot)
        before = sha256(source)
        for cfg in (original, config.load(self.path)):
            opened = reopen(cfg, first.directory, first.run_id)
            self.assertEqual(opened.cfg, first.cfg)
            self.assertEqual(opened.identity, first.identity)
        for section, option, value in (("data", "validation_split", .2),
                                       ("training", "gradient_every", 5),
                                       ("lora", "down_init", "weight_svd")):
            cfg = config.load(self.path)
            cfg[section][option] = value
            with self.subTest(option=option), self.assertRaisesRegex(UserError, "配置"):
                reopen(cfg, first.directory, first.run_id)
        self.assertNotIn("down_init", original["lora"])
        self.assertEqual(sha256(source), before)

    def test_reopen_030_snapshot_without_changing_its_default_or_files(self):
        first = self.fit()
        source = first.directory / "resolved.json"
        snapshot = read_json(source)
        snapshot["engine_version"] = snapshot["identity"]["version"] = "0.3.0"
        snapshot["config"]["runtime"].pop("compute_mode")
        snapshot["config"]["runtime"].pop("kernel_mode")
        write_json(source, snapshot)
        before = sha256(source)
        for cfg in (snapshot["config"], config.load(self.path)):
            opened = reopen(cfg, first.directory, first.run_id)
            self.assertEqual(opened.identity["execution"], "deterministic-v2")
            self.assertEqual(opened.identity["settings"], first.identity["settings"])
        cfg = config.load(self.path)
        cfg["runtime"]["compute_mode"] = "fast_int8"
        with self.assertRaisesRegex(UserError, "配置"):
            reopen(cfg, first.directory, first.run_id)
        self.assertEqual(sha256(source), before)

    def test_dev2_snapshot_and_checkpoint_upgrade_only_in_memory(self):
        first = self.fit()
        saved = first.directory / "checkpoints/step_00000002"
        snapshot = read_json(first.directory / "resolved.json")

        def as_dev2(identity, meta):
            identity["version"] = "0.1.0.dev2"
            for k in ("adapter", "contract"):
                identity.pop(k)
                meta.pop(k)

        self.modify_state(saved, as_dev2)
        as_dev2(snapshot["identity"], snapshot)
        snapshot["engine_version"] = snapshot["identity"]["version"]
        snapshot["config"]["components"].pop("adapter")
        write_json(first.directory / "resolved.json", snapshot)
        before = {f: sha256(f) for f in first.directory.rglob("*") if f.is_file()}
        for cfg in (snapshot["config"], config.load(self.path)):
            opened = reopen(cfg, first.directory, first.run_id)
            self.assertEqual(opened.adapter.id, "lora")
            self.assertEqual(opened.identity, first.identity)
        self.assertNotIn("adapter", snapshot["config"]["components"])
        self.assert_equal_trajectory(first, self.fit(saved))
        self.assertEqual(before, {f: sha256(f) for f in first.directory.rglob("*") if f.is_file()})

    def test_incompatible_contract_blocked_before_model_resolution(self):
        first = self.fit()
        saved = first.directory / "checkpoints/step_00000002"
        cfg = config.load(self.path)
        cfg["resume"]["state"] = str(saved)
        before = set((self.root / "runs").iterdir())
        changed = (("adapter", "other"), ("contract", {**first.identity["contract"], "adapter": 2}),
                   ("execution", "deterministic-v3"), ("environment", {}), ("settings", "bad"))
        for key, value in changed:
            def mutate(identity, meta, k=key, v=value):
                identity.update(first.identity)
                identity[k] = v
                meta.update({name: identity[name] for name in ("adapter", "contract")})

            self.modify_state(saved, mutate)
            with (self.subTest(key), patch("lp_trainer.models.inputs.describe",
                                           side_effect=AssertionError("acquisition")),
                  self.assertRaisesRegex(UserError, key)):
                prepare(cfg)
        self.assertEqual(before, set((self.root / "runs").iterdir()))

    def test_inspect_rejects_incomplete_input_identity_with_valid_file_hashes(self):
        first = self.fit()
        saved = first.directory / "checkpoints/step_00000002"
        for key, bad in (("data", "x" * 64), ("settings", "00"), ("environment", {}),
                         ("components", {"network": " "}), ("components", [])):
            for missing in (True, False):
                def mutate(identity, meta, k=key, value=bad, remove=missing):
                    identity.update(first.identity)
                    if remove:
                        del identity[k]
                    else:
                        identity[k] = value

                with self.subTest(key=key, missing=missing, value=bad):
                    self.modify_state(saved, mutate)
                    with self.assertRaisesRegex(UserError, key):
                        inspect_state(saved)

    def test_unknown_legacy_and_mixed_shapes_are_rejected(self):
        run = prepare(config.load(self.path))
        old = {k: v for k, v in run.identity.items() if k not in ("adapter", "contract")}
        for version in ("0.1.0.dev0", "0.1.0.dev1", "0.1.0.dev3", "unknown"):
            with self.subTest(version), self.assertRaises(UserError):
                verify_identity({**old, "version": version}, run.identity)
        for key in ("adapter", "contract"):
            with self.subTest(key), self.assertRaises(UserError):
                verify_identity({**old, "version": "0.1.0.dev2", key: run.identity[key]}, run.identity)

    def test_staged_source_replacement_rejected_before_loading_models(self):
        import shutil

        base = self.fit()
        for kind in ("state", "weights"):
            source = base.directory / ("checkpoints/step_00000002" if kind == "state"
                                       else "exports/same-step_00000002.safetensors")
            path = self.root / source.name
            if kind == "state":
                shutil.copytree(source, path)
            else:
                shutil.copyfile(source, path)
            cfg = config.load(self.path)
            cfg["resume"][kind] = str(path)
            prepared = prepare(cfg)
            record = read_json(prepared.directory / "resolved.json")
            self.assertIn(kind, record["resume_source"])
            if kind == "state":
                # Different valid manifest and payloads for the same settings and step.
                other = self.fit()
                shutil.copytree(other.directory / "checkpoints/step_00000002", path, dirs_exist_ok=True)
                inspect_state(path)
            else:
                shutil.copyfile(base.directory / "exports/same.safetensors", path)
            reopened = reopen(cfg, prepared.directory, prepared.run_id)
            with self.subTest(kind), self.assertRaisesRegex(UserError, "准备后续训"), reopened.stage("train"):
                self.fail("replaced source reached the train stage")
            self.assertFalse((prepared.directory / "training.started").exists())

    def test_cast_overflow_is_rejected_before_any_parameter_is_modified(self):
        params = {"ok": torch.tensor([1.0]), "overflow": torch.tensor([2.0])}
        incoming = {"ok": torch.tensor([99.0]), "overflow": torch.tensor([1e40], dtype=torch.float64)}
        with self.assertRaisesRegex(UserError, "overflow"):
            restore_parameters(incoming, params)
        self.assertEqual([p.item() for p in params.values()], [1.0, 2.0])

    def test_manifest_and_staged_worker_cannot_change_adapter(self):
        run = self.fit()
        folder = run.directory
        state = folder / "checkpoints/step_00000002"
        manifest = read_json(state / "manifest.json")
        snapshot = read_json(folder / "resolved.json")
        for key, value in (("adapter", "unknown"), ("contract", {**run.identity["contract"], "model": 2})):
            write_json(state / "manifest.json", {**manifest, key: value})
            with self.assertRaisesRegex(UserError, key):
                inspect_state(state)
            write_json(folder / "resolved.json", {**snapshot, key: value})
            with self.assertRaisesRegex(UserError, key):
                reopen(run.cfg, folder, run.run_id)

    def test_dry_resume_compares_actual_data_and_model_before_writes(self):
        run = self.fit()
        cfg = config.load(self.path)
        cfg["resume"]["state"] = str(run.directory / "checkpoints/step_00000002")
        before = set((self.root / "runs").iterdir())
        self.assertEqual(preflight(cfg).manifest["digest"], run.inputs["digest"])
        for path, field in ((self.root / "data/0.txt", "data"),
                            (self.root / "model/transformer/model.safetensors", "components")):
            old = path.read_bytes()
            try:
                if field == "data":
                    path.write_text("changed", encoding="utf8")
                else:
                    tensors = {k: v.clone() for k, v in load_file(path).items()}
                    tensors["video_embedder.weight"].add_(0.1)
                    save_file(tensors, path)
                with self.subTest(field), self.assertRaisesRegex(UserError, field):
                    preflight(cfg)
            finally:
                path.write_bytes(old)
        self.assertEqual(before, set((self.root / "runs").iterdir()))

    def test_invalid_cursor_or_boolean_metadata_prevent_dry_resume(self):
        first = self.fit()
        saved = first.directory / "checkpoints/step_00000002"
        cfg = config.load(self.path)
        cfg["resume"]["state"] = str(saved)
        state = read_json(saved / "state.json")
        meta = read_json(saved / "manifest.json")
        for k, v in (("offset", 1), ("offset", False), ("epoch", -1), ("params", ["p", "p"]),
                     ("python_random", [3, [0], None]), ("run_id", "../escape")):
            write_json(saved / "state.json", {**state, k: v})
            self.modify_state(saved, lambda *_: None)
            with self.subTest(k, value=v), self.assertRaises(UserError):
                preflight(cfg)
        write_json(saved / "state.json", state)
        write_json(saved / "manifest.json", {**meta, "step": 2.0})
        with self.assertRaisesRegex(UserError, "步数"):
            inspect_state(saved)

    def test_payload_headers_are_checked_even_with_new_valid_hashes(self):
        saved = self.fit().directory / "checkpoints/step_00000002"
        manifest = read_json(saved / "manifest.json")
        for file, mode in (("optimizer/adamw.safetensors", "step"), ("optimizer/adamw.safetensors", "shape"),
                           ("trainable.safetensors", "missing"), ("rng/streams.safetensors", "dtype")):
            path = saved / file
            old = path.read_bytes()
            data = {k: v.clone() for k, v in load_file(path).items()}
            if mode == "step":
                data[next(k for k in data if k.endswith(".step"))].fill_(1)
            elif mode == "shape":
                data[next(k for k in data if k.endswith(".exp_avg"))] = torch.ones(1)
            elif mode == "missing":
                data.pop(next(iter(data)))
            else:
                data["flow"] = data["flow"].float()
            save_file(data, path)
            modified = copy.deepcopy(manifest)
            modified["files"][file] = {"size": path.stat().st_size, "sha256": sha256(path)}
            write_json(saved / "manifest.json", modified)
            with self.subTest(mode), self.assertRaisesRegex(UserError, "张量|更新次数"):
                inspect_state(saved)
            path.write_bytes(old)
            write_json(saved / "manifest.json", manifest)
        self.assertEqual(inspect_state(saved)["step"], 2)

    def test_dev1_experimental_execution_can_be_inspected_but_never_resumed(self):
        first = self.fit()
        saved = first.directory / "checkpoints/step_00000002"

        def old(identity, meta):
            identity.update(version="0.1.0.dev1", execution="deterministic-v1")
            for k in ("base_model", "adapter", "contract"):
                identity.pop(k)
                meta.pop(k)

        self.modify_state(saved, old)
        self.assertEqual(inspect_state(saved)["identity"]["execution"], "deterministic-v1")
        with self.assertRaises(UserError):
            inspect_state(saved, first.identity)
        cfg = config.load(self.path)
        cfg["resume"]["state"] = str(saved)
        with self.assertRaisesRegex(UserError, "旧保存点"):
            preflight(cfg)
