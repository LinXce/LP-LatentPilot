"""Measured batch suggestions are read-only and require full, matching exposures."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from lp_service import batch_history, measurement_index
from lp_service.tuning import Tuner
from lp_trainer import __version__
from lp_trainer.batch_search import search
from lp_trainer.plan import training_plan


class BatchHistory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.file = self.home / "batch-measurements.json"
        self.card = dict(device="cuda", name="local GPU", engine=__version__, capability=[12, 0],
                         driver=13050, total_mib=8192, free_mib=7500, torch="2.13.test")
        self.args = dict(batch_size=1, gradient_accumulation_steps=4, max_steps=6, max_epochs=0,
                         warmup_steps=0, seed=36, optimizer="muon")
        self.cfg = dict(training=self.args, runtime=dict(device="cuda", vram_budget_gib=7, low_vram=False),
                        components=dict(adapter="lora"), lora=dict(rank=32), model=dict(root="private_repo"),
                        data=dict(directory="private_samples"), resume=dict(state=""))
        rows = [dict(bucket=[64, 64], prompt="private_words", repeats=12)]
        self.checked = SimpleNamespace(samples=rows, plan=training_plan(self.args, rows))
        _, work, options = search(self.checked, self.cfg, 4, "balanced", False)
        self.identity = dict(data="secret_content_hash", hashes={"private_weight": "model_hash"})
        self.result = dict(machine=self.card, inputs=measurement_index.signature(self.identity),
                           measured_at=int(time.time()), work=work, results=[
                              dict(opt, it_per_sec=r, median_it_per_sec=r, peak_reserved_mib=v)
                              for opt, r, v in zip(options, [1, 1.1, .97], [6000, 6500, 5500], strict=True)])
        self.tuner = Tuner(None, SimpleNamespace(home=self.home))

    def save(self, **extra):
        self.tuner._remember(self.cfg, {**self.result, **extra})

    def pick(self, strategy="auto", **overrides):
        values = dict(cfg=self.cfg, checked=self.checked, card=self.card, identity=self.identity,
                      decision={"strategy": strategy} if strategy else None)
        return batch_history.select(self.home, **{**values, **overrides})

    def test_reopen_policy_and_no_forecast_or_personal_paths(self):
        self.save()
        self.assertFalse(self.tuner.measurements)
        self.assertFalse((self.home / "operator-measurements.json").exists())
        saved = self.file.read_text(encoding="utf8")
        self.assertNotIn("private_", saved)
        self.assertNotIn("secret_content_hash", saved)
        self.assertEqual(self.pick()["suggested"]["batch"], 2)
        self.assertEqual(self.pick("speed")["suggested"]["batch"], 2)
        self.assertEqual(self.pick("memory")["suggested"]["batch"], 4)
        self.assertEqual(self.pick(None)["goal"], "balanced")
        self.assertIsNone(self.pick("precision"))
        self.assertIsNone(self.pick("compatible"))
        self.assertEqual(self.args["batch_size"], 1)
        self.assertEqual(self.pick()["budget_mib"], 7168)
        for key, value in dict(name="other", driver=13060, torch="2.13", free_mib=5120,
                               capability=[8, 9], total_mib=4096).items():
            self.assertIsNone(self.pick(card=dict(self.card, **{key: value})), key)
        self.assertIsNone(self.pick(identity=dict(self.identity, data="different")))
        self.assertIsNone(self.pick(identity=dict(self.identity, hashes={"private_weight": "replaced"})))
        self.assertIsNone(self.pick(cfg=dict(self.cfg, resume=dict(state="saved"))))
        for key, value in dict(seed=37, optimizer="adamw", max_steps=7, batch_size=2,
                               learning_rate=.003, stages=[{}]).items():
            self.assertIsNone(self.pick(cfg=dict(self.cfg, training=dict(self.args, **{key: value}))), key)
        self.assertIsNone(self.pick(cfg=dict(self.cfg, lora={"rank": 8})))

    def test_decline_partial_workload_profiles_and_corrupt_records(self):
        work = self.result["work"]
        for extra in ({"cached": True}, {"machine": dict(self.card, driver=None)},
                      {"work": dict(work, profile=True)}, {"work": dict(work, measured=1)},
                      {"work": dict(work, source_plan=dict(work["source_plan"], partial=True))}):
            self.save(**extra)
            self.assertFalse(self.file.exists())
        self.save()
        original = self.file.read_bytes()
        rows = [dict(bucket=[64, 64], prompt="", repeats=5), dict(bucket=[80,64], prompt="", repeats=7)]
        self.assertIsNone(self.pick(checked=SimpleNamespace(samples=rows, plan=self.checked.plan)))
        for edit in (dict(batch=4), dict(id="current"), dict(changes={"compute_mode":"fast_int8"}),
                     dict(peak_reserved_mib=-1), dict(it_per_sec=True), dict(accumulation=0)):
            doc = json.loads(original)
            doc["reports"][0]["results"][1].update(**edit)
            self.file.write_text(json.dumps(doc), encoding="utf8")
            self.assertIsNone(self.pick(), edit)
        for invalid in ("{}", "[]", "{", '{"version":1,"reports":["test"]}', " " * 600000):
            self.file.write_text(invalid, encoding="utf8")
            self.assertIsNone(self.pick())
        self.save(measured_at=int(time.time()) - measurement_index.TTL - 1)
        self.assertIsNone(self.pick())

    def test_newest_majority_and_peak_guard(self):
        row = self.result["results"][1]
        for rate, expected in [(1.01, False), (1.10, False), (1.15, True), (1.02, False)]:
            row.update(it_per_sec=rate, median_it_per_sec=rate)
            self.save()
            self.assertEqual(bool(self.pick()), expected)
        row.update(it_per_sec=1.1, median_it_per_sec=1.1, peak_reserved_mib=7200)
        self.save()
        self.assertIsNone(self.pick())
        row.update(peak_reserved_mib=6500)
        self.save()
        self.assertIsNone(self.pick())
        for _ in range(4):
            self.save()
        self.assertEqual(self.pick()["measurements"], 5)
