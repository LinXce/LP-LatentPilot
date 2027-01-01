import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from lp_trainer import checkpoint, config
from lp_trainer.cache import Reader, encode
from lp_trainer.core import train
from lp_trainer.export import initialize_weights
from lp_trainer.files import UserError, read_json, sha256, write_json
from lp_trainer.methods.lora import inject, parameters
from lp_trainer.models.inputs import describe
from lp_trainer.models.moss import MossDiT, load_dit
from lp_trainer.objectives import interpolate
from lp_trainer.plan import cursor
from lp_trainer.run import prepare, reopen, request_stop
from tests.fixtures import DIT, tiny_pipeline


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name).resolve()
        cls.path = tiny_pipeline(cls.root)

    def setUp(self):
        self.events = []
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def run_case(self, extra="", **options):
        cfg = config.load(self.path)
        cfg["training"].update(options)
        if extra:
            cfg["resume"].update(extra)
        run = prepare(cfg)

        def emit(kind, **values):
            self.events.append((kind, values))

        run.emit = emit
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        return run

    def fit(self, run):
        with run.stage("train"):
            return train(run)

    def test_cpu_offline_full_resume(self):
        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
            a = self.run_case()
            self.assertEqual(self.fit(a), 0)
            saved = a.directory / "checkpoints/step_00000002"
            snapshot = {p: sha256(p) for p in a.directory.rglob("*") if p.is_file()}
            b = self.run_case({"state": str(saved)})
            self.assertEqual(self.fit(b), 0)
        self.assertNotEqual(a.directory, b.directory)
        self.assertEqual(snapshot, {p: sha256(p) for p in a.directory.rglob("*") if p.is_file()})
        steps = [(e["step"], e["epoch"]) for k, e in self.events if k == "progress"]
        self.assertEqual(steps, [(1, 1), (2, 1), (3, 2), (4, 2), (3, 2), (4, 2)])
        for part in ("trainable.safetensors", "optimizer/adamw.safetensors", "rng/streams.safetensors"):
            files = [load_file(r.directory / "checkpoints/step_00000004" / part) for r in (a, b)]
            self.assertEqual(files[0].keys(), files[1].keys())
            self.assertTrue(all(torch.equal(files[0][k], files[1][k]) for k in files[0]))
        self.assertTrue((a.directory / "exports/same.safetensors").is_file())
        with self.assertRaises(UserError):
            self.fit(a)

    def test_mp_resumes_an_equivalent_resolution_checkpoint_only(self):
        original = self.run_case()
        self.assertEqual(self.fit(original), 0)
        cfg = config.load(self.path)
        cfg["resume"]["state"] = str(original.directory / "checkpoints/step_00000002")
        side = cfg["data"].pop("resolution")
        # Changing the budget by one pixel must not reuse a checkpoint, even
        # when an aligned bucket happens to be identical on every input.
        cfg["data"]["megapixels"] = (side ** 2 + 1) / 1_000_000
        with self.assertRaisesRegex(UserError, "settings"):
            prepare(cfg)
        cfg["data"]["megapixels"] = side ** 2 / 1_000_000
        resumed = prepare(cfg)
        for kind in ("latents", "text"):
            with resumed.stage("cache-" + kind):
                self.assertEqual(encode(resumed, kind), 0)
        self.assertEqual(self.fit(resumed), 0)
        final = "checkpoints/step_00000004/trainable.safetensors"
        self.assertEqual(sha256(original.directory / final), sha256(resumed.directory / final))
        self.assertNotIn("resolution", resumed.cfg["data"])

    def test_previous_default_checkpoint_resumes_without_token_limit(self):
        cfg = config.load(self.path)
        cfg["data"]["max_tokens"] = 4096
        original = prepare(cfg)
        for kind in ("latents", "text"):
            with original.stage("cache-" + kind):
                self.assertEqual(encode(original, kind), 0)
        self.assertEqual(self.fit(original), 0)
        saved = original.directory / "checkpoints/step_00000002"
        resumed = self.run_case({"state": str(saved)})
        self.assertEqual(resumed.cfg["data"]["max_tokens"], 0)
        self.assertEqual(self.fit(resumed), 0)
        self.assertEqual(sha256(original.directory / "checkpoints/step_00000004/trainable.safetensors"),
                         sha256(resumed.directory / "checkpoints/step_00000004/trainable.safetensors"))

    def test_disconnected_stdout_still_saves_and_reports(self):
        class Gone(io.StringIO):
            def write(self, text):
                raise BrokenPipeError("reader closed")

        run = self.run_case(max_steps=1)
        del run.emit  # Use the real journal rather than the suite's event recorder.
        with redirect_stdout(Gone()):
            self.assertEqual(self.fit(run), 0)
        done = read_json(run.directory / "result.json")
        self.assertTrue(done["saved"])
        self.assertEqual(done["step"], 1)
        records = (run.directory / "events.jsonl").read_text(encoding="utf8").splitlines()
        self.assertEqual(json.loads(records[-1])["event"], "completed")
        self.assertTrue((run.directory / "exports/same.safetensors").is_file())

    def test_resume_checks_contents_even_when_source_changes(self):
        import shutil

        a = self.run_case()
        self.fit(a)
        clone = self.root / "moved"
        shutil.copytree(self.root / "model", clone)
        cfg = config.load(self.path)
        cfg["resume"]["state"] = str(a.directory / "checkpoints/step_00000002")
        cfg["model"].update(root=str(clone), offline=True)
        prepare(cfg)
        file = clone / "transformer/model.safetensors"
        tensors = {k: v.clone() for k, v in load_file(file).items()}
        tensors["video_embedder.weight"].add_(.1)
        save_file(tensors, file)
        with self.assertRaisesRegex(UserError, "components"):
            prepare(cfg)

    def test_weight_initialization_and_rejection(self):
        a = self.run_case()
        self.fit(a)
        weight = a.directory / "exports/same.safetensors"
        b = self.run_case({"weights": str(weight)}, max_steps=1, learning_rate=0.001)
        self.events.clear()
        self.fit(b)
        self.assertEqual([v["start_step"] for k, v in self.events if k == "training"], [0])
        self.assertEqual([v["step"] for k, v in self.events if k == "progress"], [1])
        with self.assertRaisesRegex(UserError, "alpha"):
            initialize_weights(weight, inject(MossDiT(DIT), 4, 8))
        with self.assertRaisesRegex(UserError, "settings"):
            self.run_case({"state": str(a.directory / "checkpoints/step_00000002")},
                          learning_rate=0.002)
        cfg = config.load(self.path)
        cfg["resume"]["weights"] = str(weight)
        cfg["lora"]["rank"] = 2
        with self.assertRaisesRegex(UserError, "秩不匹配"):
            prepare(cfg)

    def test_stop_binds_pid_and_saves_once(self):
        run = self.run_case(save_every=0)
        original = run.emit
        def emit(kind, **fields):
            original(kind, **fields)
            if kind == "progress" and fields["step"] == 1:
                request_stop(run.directory)
                request_stop(run.directory)
        run.emit = emit
        with run.stage("train"):
            write_json(run.control / "stop.request", {"run_id": run.run_id, "pid": -1})
            self.assertFalse(run.stopping())
            self.assertEqual(train(run), 130)
        self.assertEqual([e["step"] for k, e in self.events if k == "checkpoint"], [1])
        state = checkpoint.inspect_state(run.directory / "checkpoints/step_00000001")
        self.assertEqual((state["epoch"], state["offset"]), (0, 2))
        self.assertFalse((run.directory / "active.json").exists())
        self.assertEqual(read_json(run.directory / "result.json")["status"], "stopped")
        self.assertFalse((run.directory / "exports/same.safetensors").exists())

    def test_bad_cache_and_partial_checkpoint(self):
        run = self.run_case()
        broken = next((run.directory / "cache/text").glob("*.safetensors"))
        broken.write_bytes(b"incomplete")
        with self.assertRaisesRegex(UserError, "cache-text"):
            Reader(run)
        with run.stage("cache-text"):
            self.assertEqual(encode(run, "text"), 0)
        self.assertEqual(self.events[-1][1]["hits"], 2)
        original = checkpoint._save_tensors
        def fail(path, tensors):
            if "step_00000004" in str(path):
                raise OSError("injected disk error")
            original(path, tensors)
        with patch.object(checkpoint, "_save_tensors", side_effect=fail):
            with self.assertRaisesRegex(OSError, "injected disk"):
                self.fit(run)
        saves = run.directory / "checkpoints"
        checkpoint.inspect_state(saves / "step_00000002")
        with self.assertRaises(UserError):
            checkpoint.inspect_state(saves / "step_00000004.partial")
        self.assertFalse((saves / "step_00000004").exists())
        (saves / "step_00000002/trainable.safetensors").write_bytes(b"damaged")
        with self.assertRaisesRegex(UserError, "损坏"):
            checkpoint.inspect_state(saves / "step_00000002")

    def test_cache_stop_and_mismatched_identity(self):
        cfg = config.load(self.path)
        run = prepare(cfg)
        with run.stage("cache-latents"):
            request_stop(run.directory)
            self.assertEqual(encode(run, "latents"), 130)
        self.assertFalse((run.directory / "checkpoints").exists())
        events = [json.loads(line) for line in
                  (run.directory / "events.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual([e["event"] for e in events], ["prepared", "stage", "stopped"])
        with self.assertRaises(UserError):
            reopen(cfg, run.directory, "wrong-id")

    def test_single_file_fused_qkv(self):
        cfg = config.load(self.path)
        params = load_file(self.root / "model/transformer/model.safetensors")
        fused = {k: v for k, v in params.items()}
        for i in range(DIT["num_layers"]):
            prefix = f"layers.{i}.proj."
            fused[prefix + "qkv.weight"] = torch.cat(
                [fused.pop(prefix + key + ".weight") for key in "qkv"])
        split = self.root / "split.safetensors"
        save_file({"diffusion_model." + k: v for k, v in fused.items()}, split)
        cfg["model"]["transformer"] = str(split)
        parts = describe(cfg["model"], full=False)
        net = load_dit(parts["transformer"], torch.device("cpu"), torch.float32, 0)
        self.assertTrue(all(torch.equal(net.state_dict()[k], v) for k, v in params.items()))

    def test_fixed_probe_can_learn(self):
        torch.manual_seed(9)
        model = MossDiT(DIT)
        targets = inject(model, 4, 4)
        optimizer = torch.optim.AdamW(parameters(targets).values(), lr=0.01)
        clean, noise = torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4)
        x, velocity = interpolate(clean, noise, 0.5)
        context = torch.randn(1, 7, 32)
        t = torch.tensor([500])

        def probe():
            return torch.nn.functional.mse_loss(model(x, t, context), velocity)

        with torch.no_grad():
            before = probe().item()
        for _ in range(100):
            optimizer.zero_grad(set_to_none=True)
            loss = probe()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            after = probe().item()
        self.assertLess(after, 0.90 * before, (before, after))
        self.assertTrue(any(torch.count_nonzero(v.up) for v in targets.values()))

    def test_nonfinite_loss_not_saved(self):
        run = self.run_case()
        with patch("lp_trainer.objectives.flow_loss", return_value=torch.tensor(float("inf"))):
            with self.assertRaisesRegex(UserError, "非有限"):
                self.fit(run)
        self.assertFalse((run.directory / "checkpoints").exists())
        self.assertFalse((run.directory / "exports").exists())
        self.assertFalse((run.directory / "result.json").exists())

    def test_math_and_trainable_whitelist(self):
        clean, noise = torch.tensor(2.0), torch.tensor(6.0)
        for sigma, x in [(0, 2), (0.5, 4), (1, 6)]:
            self.assertEqual(interpolate(clean, noise, sigma), (x, 4))
        self.assertEqual(cursor(3, 7, 2), (0, 6))
        self.assertEqual(cursor(4, 7, 2), (1, 0))
        model = MossDiT(DIT)
        args = (torch.randn(1, 8, 3, 5), torch.tensor([500]), torch.randn(1, 7, 32))
        with torch.no_grad():
            baseline = model(*args)
        targets = inject(model, 4, 4)
        out = model(*args)
        self.assertTrue(torch.equal(baseline, out))
        out.float().square().mean().backward()
        params = parameters(targets)
        self.assertEqual(len(params), DIT["num_layers"] * 12)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in params.values()))
        with self.assertRaises(UserError):
            inject(model, 4, 4)
