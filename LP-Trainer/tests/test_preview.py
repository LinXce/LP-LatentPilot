import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image
from safetensors.torch import load_file

from lp_trainer import sampling
from lp_trainer.cache import Reader, encode
from lp_trainer.config import load
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json
from lp_trainer.models.encoders import Captions
from lp_trainer.models.moss import MossDiT
from lp_trainer.models.token_plan import Unsupported
from lp_trainer.run import prepare, request_stop
from lp_trainer.sampling import due, sigmas
from tests.fixtures import DIT, tiny_pipeline


class PreviewDeviceTests(unittest.TestCase):
    def test_random_state_is_forked_on_the_requested_device(self):
        model = torch.nn.Identity()
        with (patch("torch.random.fork_rng") as fork,
              patch("torch.cuda.current_device", return_value=2) as current):
            for name, expected in (("cpu", []), ("cuda:0", [0]), ("cuda", [2])):
                with self.subTest(device=name), sampling.isolated(model, torch.device(name)):
                    fork.assert_called_with(devices=expected)
                    self.assertFalse(model.training)
                self.assertTrue(model.training)
            current.assert_called_once_with()


class PreviewTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = tiny_pipeline(self.root)
        self.enterContext(redirect_stdout(io.StringIO()))

    def setup_run(self, preview=True, *, enabled=True):
        cfg = load(self.path)
        cfg["training"].update(max_steps=2, save_every=0)
        cfg["runtime"]["cache_dir"] = str(self.root / "shared")
        if preview:
            cfg["sample"].update(enabled=enabled, prompts=["a lake"], negative_prompt="noise", skip_layer=0,
                                 steps=3, width=64, height=80, every_steps=1, at_start=True)
        r = prepare(cfg)
        for kind in ("latents", "text"):
            with r.stage("cache-" + kind):
                self.assertEqual(encode(r, kind), 0)
        return r

    def test_overlength_fails_before_loading_encoder(self):
        (self.root / "data/2.txt").write_text("a" * 90, encoding="utf8")
        cfg = load(self.path)
        cfg["data"]["max_tokens"] = 16
        with self.assertRaisesRegex(UserError, r"2\.txt.+token"):
            prepare(cfg)
        # Older MOSS templates unsupported by a read-only check must retain
        # the encoder-side guard, including when loading a prepared task.
        with patch("lp_trainer.models.token_plan.counter", side_effect=Unsupported("template")):
            run = prepare(cfg)
        with (run.stage("cache-text"),
              patch("lp_trainer.models.encoders.Captions._load", side_effect=AssertionError("loaded")),
              self.assertRaisesRegex(UserError, r"2\.txt.+token")):
            encode(run, "text")

    def test_long_prompts_and_cache_respect_only_the_selected_limit(self):
        cfg = load(self.path)
        cfg["runtime"]["cache_dir"] = str(self.root / "shared")
        cfg["sample"].update(prompts=["a" * 4097], negative_prompt="noise")
        run = prepare(cfg)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        sample = run.inputs["conditions"]["0"]
        reader = Reader(run)
        self.assertLess(reader.max_training_tokens, 4097)
        tensor = reader.tensor(sample, "text", "cpu")
        self.assertEqual(tensor.shape[1], 4097)
        again = prepare(cfg)
        with (again.stage("cache-text"),
              patch.object(Captions, "_load", side_effect=AssertionError("cache miss"))):
            self.assertEqual(encode(again, "text"), 0)

        # With a shared cache, a lower explicit cap must still be enforced.
        limited_cfg = {**cfg, "data": {**cfg["data"], "max_tokens": 4096}}
        with self.assertRaisesRegex(UserError, r"sample/0.+4097.+data.max_tokens=4096"):
            prepare(limited_cfg)
        with patch("lp_trainer.models.token_plan.counter", side_effect=Unsupported("template")):
            limited = prepare(limited_cfg)
        with (limited.stage("cache-text"),
              patch.object(Captions, "_load", side_effect=AssertionError("loaded")),
              self.assertRaisesRegex(UserError, r"sample/0.+4097.+data.max_tokens=4096")):
            encode(limited, "text")

    def test_explicit_long_prompt_limit_is_inclusive_and_no_truncation(self):
        cfg = load(self.path)
        cfg["data"]["max_tokens"] = 8192
        run = prepare(cfg)
        captions = Captions(run.parts, cfg, torch.device("cpu"), run.emit)
        sample = {"caption": "example.txt", "prompt": "a" * 8192}
        self.assertEqual(captions._tokenize(sample).shape[-1], 8192)
        sample["prompt"] += "a"
        with self.assertRaisesRegex(UserError, "8193.+8192"):
            captions._tokenize(sample)

    def test_schedule_and_triggers(self):
        times = sigmas(4, 5)
        self.assertEqual(times.numel(), 5)
        self.assertTrue((times[:-1] > times[1:]).all())
        self.assertAlmostEqual(float(times[-2]), .024, places=6)
        self.assertEqual(times[-1].item(), 0.)
        self.assertEqual(sigmas(1, 5).tolist(), [1., 0.])
        group = dict(prompts=["test"], every_steps=0, every_epochs=3, at_end=True)
        self.assertTrue(due(group, 5, 3, True, 10))
        self.assertFalse(due(group, 5, 3, False, 10))
        self.assertTrue(due(group, 10, 4, False, 10))

    def test_disabled_sampling_never_caches_or_draws_and_manual_sampling_remains_available(self):
        from lp_trainer.preview_inputs import manual

        run = self.setup_run(enabled=False)
        self.assertNotIn("0", run.inputs["conditions"])
        self.assertNotIn("negative", run.inputs["conditions"])
        original = run.inputs
        # A manual request can still read the prefilled prompts without populating the cache.
        session = Mock(model=torch.nn.Linear(1, 1), device=torch.device("cpu"))
        with manual(run, session, None, "") as reader:
            self.assertEqual(reader.conditions["0"]["prompt"], "a lake")
            self.assertEqual(reader.conditions["negative"]["prompt"], "noise")
        self.assertIs(run.inputs, original)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        self.assertFalse((run.directory / "samples").exists())
        result = read_json(run.directory / "result.json")
        self.assertEqual(result["sample_errors"], 0)
        self.assertEqual(result["preview_seconds"], 0)

    def test_samples_and_training_rng_are_independent(self):
        a, b = self.setup_run(False), self.setup_run()
        for run in (a, b):
            with run.stage("train"):
                self.assertEqual(train(run), 0)
        files = sorted((b.directory / "samples").glob("*.png"))
        self.assertEqual(len(files), 3)
        for step, file in enumerate(files):
            with Image.open(file) as im:
                self.assertEqual(im.size, (64, 80))
                meta = json.loads(im.info["lp_trainer"])
                self.assertEqual((meta["step"], meta["seed"]), (step, 42))
                self.assertEqual(meta["prompt"], "a lake")
                self.assertEqual((meta["sampler"], meta["iterations"]), ("euler", 3))
                self.assertEqual((meta["width"], meta["height"]), im.size)
                self.assertFalse(meta["ema"])
        self.assertFalse((a.directory / "samples").exists())
        for payload in ("trainable.safetensors", "optimizer/muon.safetensors", "rng/streams.safetensors"):
            x, y = [load_file(run.directory / "checkpoints/step_00000002" / payload) for run in (a, b)]
            self.assertEqual(x.keys(), y.keys())
            self.assertTrue(all(torch.equal(x[k], y[k]) for k in x))

    def test_prompt_list_sets_each_image_size_seed_and_metadata(self):
        rows = [dict(prompt="横向 lake", width=96, height=64), dict(prompt="竖向 sky", width=64, height=80)]
        cfg = load(self.path)
        cfg["training"].update(max_steps=1, save_every=0)
        cfg["sample"].update(prompts=rows, guidance=1., steps=2, seed=11)
        run = prepare(cfg)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        files = sorted((run.directory / "samples").glob("*.png"))
        self.assertEqual(len(files), 2)
        for index, path in enumerate(files):
            row = rows[index]
            with Image.open(path) as image:
                self.assertEqual(image.size, (row["width"], row["height"]))
                meta = json.loads(image.info["lp_trainer"])
                self.assertEqual(meta["prompt"], row["prompt"])
                self.assertEqual(meta["seed"], 11 + index)
        self.assertEqual(run.cfg["sample"]["prompts"], rows)

    def test_preview_condition_cache_only_reuses_the_current_prompt(self):
        model = MossDiT(DIT).eval()
        x = torch.randn(1, 8, 4, 6)
        positive, negative = torch.randn(1, 7, 32), torch.randn(1, 7, 32)
        t1, t2 = torch.tensor([900.]), torch.tensor([100.])
        cache = {}
        with self.assertRaisesRegex(UserError, "推理"):
            model(x, t1, positive, preview_cache=cache)
        with torch.inference_mode():
            expected = model(x, t2, positive)
            expected_skip = model(x, t2, negative, skip_layer=0)
            with patch.object(model.text_embedder, "forward",
                              wraps=model.text_embedder.forward) as project:
                model(x, t1, positive, preview_cache=cache)
                model(x, t1, negative, skip_layer=0, preview_cache=cache)
                got = model(x, t2, positive, preview_cache=cache)
                got_skip = model(x, t2, negative, skip_layer=0, preview_cache=cache)
                self.assertEqual(project.call_count, 2)
                self.assertTrue(torch.equal(got, expected))
                self.assertTrue(torch.equal(got_skip, expected_skip))
                model(x.transpose(2, 3), t2, positive, preview_cache=cache)
                self.assertEqual(project.call_count, 3)
            with self.assertRaisesRegex(UserError, "推理"):
                model(x, t1, positive, context_mask=torch.ones(1, 7).bool(), preview_cache=cache)

    def test_decoder_reused_within_preview_only_and_errors_drop_cached_state(self):
        run = self.setup_run()
        run.cfg["sample"]["prompts"] = ["first", "second", "third"]
        model = torch.nn.Identity().train()
        device = torch.device("cpu")
        factory = Mock()
        latent = torch.zeros(1, 1, 1, 1)
        with patch.object(sampling, "denoise", return_value=latent), patch.object(sampling, "_write"):
            for step in (1, 2):
                self.assertEqual(sampling.preview(run, model, None, device, step, 1, image_factory=factory), 0)
                self.assertTrue(model.training)
                self.assertEqual(factory.call_count, step)
            factory.return_value.decode.side_effect = [latent, RuntimeError("decoder"), latent]
            self.assertEqual(sampling.preview(run, model, None, device, 3, 1, image_factory=factory), 1)
            self.assertEqual(factory.call_count, 4)

    def test_preview_respects_remaining_capacity_without_overriding_explicit_decode(self):
        run = Mock(cfg={"sample": {"decode_device": "auto"}, "runtime": {"vram_budget_gib": 6.0}})
        gpu, cpu = torch.device("cuda"), torch.device("cpu")
        factory = Mock()
        cache = {}
        with (patch.object(torch.cuda, "mem_get_info", return_value=(12 * 2**30, 16 * 2**30)),
              patch.object(torch.cuda, "memory_reserved", return_value=5 * 2**30) as used,
              patch.object(torch.cuda, "empty_cache") as clear):
            def decode():
                return sampling.decode(run, "latent", gpu, image_factory=factory, cache=cache)[1]

            self.assertEqual(decode(), "cpu")
            clear.assert_called_once()
            self.assertEqual(set(cache), {cpu})
            run.cfg["sample"]["decode_device"] = "cuda"
            self.assertEqual(decode(), "cuda")
            self.assertFalse(cache)
            run.cfg["sample"]["decode_device"] = "auto"
            used.return_value = 2 * 2**30
            self.assertEqual(decode(), "cuda")
            self.assertEqual(set(cache), {gpu})

    def test_auto_decode_releases_failed_cuda_decoder_before_cpu_retry(self):
        run = Mock(cfg={"sample": {"decode_device": "auto"}})
        gpu, cpu = torch.device("cuda"), torch.device("cpu")
        factory = Mock()
        cached = Mock()
        cached.decode.side_effect = torch.cuda.OutOfMemoryError
        with (patch.object(torch.cuda, "mem_get_info", return_value=(4 * 2**30, 8 * 2**30)),
              patch.object(torch.cuda, "empty_cache")):
            cache = {gpu: cached}
            result, where = sampling.decode(run, "latent", gpu, image_factory=factory, cache=cache)
            self.assertEqual(where, "cpu")
            self.assertIs(result, factory.return_value.decode.return_value)
            factory.assert_called_once_with(run.parts, run.cfg, cpu, run.emit)
            self.assertEqual(cache, {cpu: factory.return_value})
            run.cfg["sample"]["decode_device"] = "cuda"
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                sampling.decode(run, "latent", gpu, image_factory=factory, cache={gpu: cached})

    def test_denoise_retries_once_only_after_discarding_cached_decoder(self):
        run = Mock()
        run.stopping.return_value = False
        gpu = torch.device("cuda")
        cache = {gpu: object()}
        with (patch.object(sampling, "denoise", side_effect=[torch.cuda.OutOfMemoryError, "ok",
                                                            torch.cuda.OutOfMemoryError]) as denoise,
              patch.object(torch.cuda, "empty_cache")):
            self.assertEqual(sampling._denoise_one(run, None, None, gpu, 1, 3, None, cache), "ok")
            self.assertFalse(cache)
            self.assertEqual(denoise.call_args_list[0], denoise.call_args_list[1])
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                sampling._denoise_one(run, None, None, gpu, 1, 3, None, cache)

    def test_sampling_error_and_stop(self):
        run = self.setup_run()
        with patch("lp_trainer.sampling.decode", side_effect=RuntimeError("test")):
            with run.stage("train"):
                self.assertEqual(train(run), 0)
        self.assertEqual(read_json(run.directory / "result.json")["sample_errors"], 3)
        self.assertTrue((run.directory / "exports/same.safetensors").is_file())
        another = self.setup_run()
        old = another.emit

        def stop(kind, **fields):
            old(kind, **fields)
            if kind == "sample_progress" and fields["step"] == 1:
                request_stop(another.directory)

        another.emit = stop
        with another.stage("train"):
            self.assertEqual(train(another), 130)
        self.assertEqual(len(list((another.directory / "samples").glob("*.png"))), 1)
        self.assertTrue((another.directory / "checkpoints/step_00000001/state.json").is_file())

    def test_shared_cache_validates_hash_and_isolates_history(self):
        first = self.setup_run()
        with patch("lp_trainer.models.encoders.Images", side_effect=AssertionError("reloaded")), \
             patch("lp_trainer.models.encoders.Captions", side_effect=AssertionError("reloaded")):
            self.setup_run()
        broken = next((self.root / "shared/text").glob("*.safetensors"))
        before = first.directory / "cache/text" / broken.name
        original = before.read_bytes()
        broken.write_bytes(b"broken")
        self.setup_run()
        self.assertEqual(before.read_bytes(), original)
        self.assertEqual(broken.read_bytes(), original)
