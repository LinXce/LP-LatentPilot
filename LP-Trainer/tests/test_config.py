import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from lp_trainer import config
from lp_trainer.data.layout import load_tags, to_layout
from lp_trainer.data.samples import build_manifest, check_data, scan
from lp_trainer.files import UserError, atomic_file, validate_name
from lp_trainer.models.discovery import plan_models
from lp_trainer.run import reserve


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "model").mkdir()
        self.ds = self.root / "图 文"
        self.ds.mkdir()
        self.path = self.root / "cfg.toml"
        self.body = """schema_version = 1
[model]
root = "model"
[data]
directory = "图 文"
[output]
name = "测试 LoRA"
"""

    def cfg(self, extra=""):
        self.path.write_text(self.body + extra, encoding="utf8")
        return config.load(self.path)

    def test_auto_checkpoint_respects_old_native_settings_and_resume(self):
        from lp_trainer.identity import settings_digest, snapshot_defaults

        cfg = self.cfg()
        self.assertFalse(cfg["runtime"].pop("auto_checkpoint"))
        self.assertFalse(snapshot_defaults(cfg)["runtime"]["auto_checkpoint"])
        auto = self.cfg("[runtime]\nauto_checkpoint=true")
        self.assertEqual(settings_digest(auto), settings_digest(cfg))
        off = self.cfg("[training]\ngradient_checkpointing=false")
        self.assertNotEqual(settings_digest(off), settings_digest(auto))
        with self.assertRaisesRegex(UserError, "重算"):
            self.cfg("[runtime]\nauto_checkpoint=true\n[training]\ngradient_checkpointing=false")
        with self.assertRaisesRegex(UserError, "auto_checkpoint"):
            self.cfg('[runtime]\nauto_checkpoint="true"')

    def test_adaptive_policy_is_optional_validated_and_resume_neutral(self):
        from lp_trainer.identity import settings_digest, snapshot_defaults

        cfg = self.cfg("[runtime]\nadaptive_cache=true")
        self.assertEqual(cfg["runtime"]["adaptive_cache_policy"], "balanced")
        digest = settings_digest(cfg)
        del cfg["runtime"]["adaptive_cache_policy"]
        self.assertEqual(snapshot_defaults(cfg)["runtime"]["adaptive_cache_policy"], "balanced")
        self.assertEqual(settings_digest(cfg), digest)
        for key in ("speed", "balanced", "memory"):
            current = self.cfg(f'[runtime]\nadaptive_cache=true\nadaptive_cache_policy="{key}"')
            self.assertEqual(current["runtime"]["adaptive_cache_policy"], key)
            self.assertEqual(settings_digest(current), digest)
        with self.assertRaisesRegex(UserError, "adaptive_cache_policy"):
            self.cfg('[runtime]\nadaptive_cache_policy="invalid"')
        self.assertFalse(self.cfg('[runtime]\nadaptive_cache_policy="memory"')["runtime"]["adaptive_cache"])

    def sample(self, name="a", caption="one tree"):
        Image.new("RGB", (171, 123), color="orange").save(self.ds / (name + ".png"))
        (self.ds / (name + ".txt")).write_text(caption, encoding="utf8")

    def test_defaults_and_explicit_values(self):
        cfg = self.cfg('[training]\nsave_every=0\ngradient_checkpointing=false')
        self.assertEqual(cfg["training"]["save_every"], 0)
        self.assertFalse(cfg["training"]["gradient_checkpointing"])
        self.assertEqual(cfg["data"]["directory"], str(self.ds))
        self.assertEqual(cfg["lora"]["rank"], 16)
        self.assertEqual(config.schema()["fields"]["training.save_every"]["minimum"], 0)

    def test_ratio_warmup_validation_and_legacy_identity(self):
        from lp_trainer.identity import settings_digest, snapshot_defaults

        current = self.cfg()
        self.assertEqual(current["training"]["warmup_ratio"], 0.)
        digest = settings_digest(current)
        del current["training"]["warmup_ratio"]
        self.assertEqual(settings_digest(current), digest)
        self.assertEqual(snapshot_defaults(current)["training"]["warmup_ratio"], 0.)
        self.assertNotIn("warmup_ratio", current["training"])
        ratio = self.cfg('[training]\nwarmup_ratio=0.05\nwarmup_steps=0')
        self.assertNotEqual(settings_digest(ratio), digest)
        for bad in ('-0.001', '1.01', 'nan', 'true', '0.05\nwarmup_steps=4'):
            with self.subTest(value=bad), self.assertRaises(UserError):
                self.cfg('[training]\nwarmup_ratio=' + bad)

    def test_max_tokens_is_an_optional_user_limit(self):
        field = config.schema()["fields"]["data.max_tokens"]
        self.assertEqual((field["default"], field["minimum"], field["maximum"]), (0, 0, None))
        self.assertEqual(self.cfg()["data"]["max_tokens"], 0)
        body = self.body
        for n in (0, 1, 4096, 4097, 8192, 16384, 131072):
            with self.subTest(limit=n):
                self.body = body.replace("[data]", f"[data]\nmax_tokens={n}")
                self.assertEqual(self.cfg()["data"]["max_tokens"], n)
        for value in ("-1", "1.5", "true", '"8192"'):
            self.body = body.replace("[data]", f"[data]\nmax_tokens={value}")
            with self.subTest(value=value), self.assertRaisesRegex(UserError, "data.max_tokens"):
                self.cfg()

    def test_partial_parse_scopes_values_but_checks_all_field_names(self):
        raw = {"schema_version": 1, "model": {"search_dirs": ["model", "./model"]},
               "data": {"subsets": [{"directory": "图 文"}]}, "training": {"batch_size": False}}
        model = config.parse(raw, self.root, models_only=True)
        self.assertEqual(model["model"]["search_dirs"], [str(self.root / "model")])
        self.assertEqual(raw["model"]["search_dirs"], ["model", "./model"])
        with self.assertRaisesRegex(UserError, "training.batch_size"):
            config.parse(raw, self.root, data_only=True)
        raw["training"]["batch_size"] = 3
        raw["model"]["search_dirs"] = ["missing"]
        preview = config.parse(raw, self.root, data_only=True)
        self.assertEqual(preview["data"]["subsets"][0]["directory"], str(self.ds))
        self.assertEqual(raw["data"]["subsets"][0]["directory"], "图 文")
        raw["model"]["unsupported"] = 1
        with self.assertRaisesRegex(UserError, "model.unsupported"):
            config.parse(raw, self.root, data_only=True)

    def test_errors_do_not_create_outputs(self):
        invalid = ['[training]\nlearning_rate=nan', '[training]\nlearning_rate=-1',
                   '[training]\nbatch_size=true', '[training]\nmax_steps=0',
                   '[lora]\nrank=0', '[lora]\nalpha=inf', '[lora]\nunknown=1',
                   '[resume]\nstate="model"\nweights="model"', 'directory="model/results"',
                   'directory="图 文/results"', 'directory=""', 'directory="a"\nparent="b"']
        for extra in invalid:
            with self.subTest(extra), self.assertRaises(UserError):
                self.cfg(extra)
        for name in ("..", "CON", "x/../a", "x\\y", "abc.", "a:b", "lpt1.txt"):
            with self.subTest(name), self.assertRaises(UserError):
                validate_name(name, "out")
        self.assertFalse((self.root / "runs").exists())

    def test_standalone_weights_can_be_siblings_of_new_runs(self):
        output = self.root / "runs"
        output.mkdir()
        weights = output / "copy.safetensors"
        weights.write_bytes(b"unchanged")
        source = '[resume]\nweights="runs/copy.safetensors"'
        self.cfg('parent="runs"\n' + source)
        self.cfg('directory="runs/fresh"\n' + source)
        for path in ("runs/copy.safetensors", "runs", "图 文/sub", "model/sub"):
            with self.subTest(path=path), self.assertRaises(UserError):
                self.cfg(f'directory="{path}"\n' + source)
        for name in ("resolved.json", "inputs.json"):
            (output / name).write_text("{}")
        with self.assertRaisesRegex(UserError, "历史任务"):
            self.cfg('directory="runs/fresh"\n' + source)
        self.assertEqual(weights.read_bytes(), b"unchanged")
        self.assertFalse((output / "fresh").exists())

    def test_local_files_only(self):
        self.body = self.body.replace('root = "model"', 'root = ""')
        with self.assertRaisesRegex(UserError, "model.root"):
            self.cfg()
        self.body = self.body.replace('root = ""', 'root = "model"\noffline=false')
        self.assertFalse(self.cfg()["model"]["offline"])
        p = self.root / "model/model.safetensors.index.json"
        for bad in ("../other.safetensors", "C:/other.safetensors", "lost.safetensors"):
            p.write_text(json.dumps({"weight_map": {"weight": bad}}))
            with self.assertRaises(UserError):
                plan_models({**self.cfg()["model"], "transformer": str(p.parent)})

    def test_pairing_and_cache_keys(self):
        self.sample("b")
        self.sample("a")
        cfg = self.cfg()
        parts = {k: {"digest": k} for k in ("vae", "tokenizer", "text_encoder")}
        old = build_manifest(cfg, parts)
        first, second = old["samples"]
        self.assertEqual(first["image"], "a.png")
        self.assertEqual(first["bucket"], [160, 112])
        (self.ds / "a.txt").write_text("changed", encoding="utf8")
        with self.assertRaises(UserError):
            check_data(cfg["data"], old)
        changed = build_manifest(cfg, parts)["samples"]
        self.assertNotEqual(changed[0]["text"], first["text"])
        self.assertEqual(changed[0]["latents"], first["latents"])
        self.assertEqual(changed[1], second)
        Image.new("RGB", (171, 123), "blue").save(self.ds / "a.png")
        updated = build_manifest(cfg, parts)["samples"][0]
        self.assertNotEqual(changed[0]["latents"], updated["latents"])
        self.assertEqual(changed[0]["text"], updated["text"])
        Image.new("RGB", (50, 50)).save(self.ds / "a.jpg")
        with self.assertRaisesRegex(UserError, "同名"):
            scan(cfg["data"])

    def test_invalid_images_captions_and_layout(self):
        self.sample()
        (self.ds / "a.txt").unlink()
        with self.assertRaisesRegex(UserError, "缺少"):
            scan(self.cfg()["data"])
        self.sample(caption=" ")
        with self.assertRaisesRegex(UserError, "为空"):
            scan(self.cfg()["data"])
        (self.ds / "a.png").write_bytes(b"broken")
        (self.ds / "a.txt").write_text("text")
        with self.assertRaisesRegex(UserError, "解码"):
            scan(self.cfg()["data"])
        table = self.root / "tags.csv"
        table.write_text("name,category\nsky,0\ntest_person,4\n", encoding="utf8")
        text = 'safe, test person, 1girl, sky. On the left, test person, blue. Japanese text reads as "hi, sky"'
        result = json.loads(to_layout(text, load_tags(table)))
        self.assertEqual(result["summary"], {"meta": ["sfw"], "characters": ["test person"],
                                              "caption": "1girl, sky"})
        self.assertEqual(result["items"][0]["position"], "left")
        self.assertEqual(result["items"][1]["text"], "hi, sky")

    def test_exclusive_concurrent_directories(self):
        out = self.cfg()["output"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            dirs = list(pool.map(lambda _: reserve(out, False), range(8)))
        self.assertEqual(len(set(dirs)), 8)
        path = dirs[0] / "old.safetensors"
        path.write_bytes(b"old")
        with self.assertRaises(UserError):
            reserve({"directory": str(dirs[0])}, False)
        with self.assertRaises(UserError):
            reserve({"directory": str(dirs[0])}, True)
        with self.assertRaises(OSError):
            with atomic_file(path, replace=False) as tmp:
                tmp.write_bytes(b"new")
        self.assertEqual(path.read_bytes(), b"old")

    def test_output_inside_history_rejected(self):
        old = self.root / "old"
        old.mkdir()
        for p in ("resolved.json", "inputs.json"):
            (old / p).write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(UserError, "历史任务"):
            self.cfg('directory="old/new"')
        with self.assertRaisesRegex(UserError, "历史任务"):
            self.cfg('[runtime]\ncache_dir="old/cache"')
        self.body = self.body.replace('root = "model"', 'root="model"\ncache_dir="old/models"')
        with self.assertRaisesRegex(UserError, "历史任务"):
            self.cfg()
        with self.assertRaisesRegex(UserError, "历史任务"):
            config.load(self.path, models_only=True)

    def test_staged_run_can_only_reopen_its_own_output(self):
        from lp_trainer.control import control_dir

        run = self.root / "existing"
        child = run / "child"
        child.mkdir(parents=True)
        for folder in (run, child):
            for marker in ("resolved.json", "inputs.json"):
                (folder / marker).write_text("{}")
        self.assertEqual(self.cfg('directory="existing"')["output"]["directory"], str(run))
        self.assertEqual(control_dir(run, run.name, run / "control"), run / "control")
        for extra in ('parent="existing"', 'directory="existing/child"', '[runtime]\ncache_dir="existing"'):
            with self.subTest(extra=extra), self.assertRaisesRegex(UserError, "历史任务"):
                self.cfg(extra)
        with self.assertRaisesRegex(UserError, "历史任务"):
            control_dir(None, run.name, run / "control")

    def test_identity_and_sampling_do_not_require_the_document_parser(self):
        # Check the lazy import boundary in a process with no test-suite imports.
        program = """
import sys
from lp_trainer.components.registry import REGISTRY
from lp_trainer.identity import snapshot_defaults
from lp_trainer.weight_trials import options

for selection in REGISTRY.matrix.values():
    cfg = {"components": selection.ids, "training": {}, "sample": {}}
    assert snapshot_defaults(cfg)["training"]["warmup_ratio"] == 0
    form = dict(seed=42, steps=2, guidance=1, negative_prompt="",
                prompts=[dict(prompt="blue", width=64, height=64)])
    assert options(cfg, form)["prompts"] == form["prompts"]
assert not {"lp_trainer.config", "lp_trainer.checkpoint", "lp_trainer.methods.lokr", "torch"} & sys.modules.keys()
"""
        subprocess.run([sys.executable, "-B", "-c", program], check=True)

    def test_cli_schema_no_torch(self):
        proc = subprocess.run([sys.executable, "-c",
            'import sys; from lp_trainer.cli import main; main(["schema"]); '
            'assert "torch" not in sys.modules and "transformers" not in sys.modules'],
            capture_output=True, check=True)
        schema = json.loads(proc.stdout)
        self.assertEqual(schema["engine_id"], "lp_trainer")
        static = Path(__file__).resolve().parents[1] / "schema.json"
        self.assertEqual(schema, json.loads(static.read_text(encoding="utf8")))
