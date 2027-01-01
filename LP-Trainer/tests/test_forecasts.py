import itertools
import unittest
from copy import deepcopy

from lp_service.forecasts import _ticks, output_space, workload
from lp_trainer.plan import preview_due, save_due


class ForecastTests(unittest.TestCase):
    def test_deduplication_and_exact_terminal_behavior(self):
        for start, target, per, every, epochs, state, end in itertools.product(
                (0, 2, 5), (6, 7, 12), (1, 3, 4), (0, 2, 3), (0, 1, 2), (-1, 0, 4), (True, False)):
            plan = dict(total_steps=target, steps_per_epoch=per, validation_files=1)
            args = dict(save_every=every, save_every_epochs=epochs, checkpoint_every=state,
                        checkpoint_every_epochs=state, checkpoint_at_end=end, ema_window=0.3)
            sample = dict(prompts=["one", "two"], at_start=True, at_end=end, every_steps=every, every_epochs=epochs)
            cfg = dict(training=args, sample=sample, output={"export_ema": True}, data={"validation_every": 2})
            weight_count = state_count = checks = 0
            images = 2
            for step in range(start+1, target+1):
                pos = step, step//per, step % per == 0, target
                weights, checkpoint = save_due(args, *pos)
                weight_count += 2 * weights
                state_count += checkpoint
                images += 2 * preview_due(sample, *pos)
                checks += step == target or step % 2 == 0
            self.assertEqual(workload(cfg, plan, start), {
                "remaining": target - start, "weights": weight_count, "states": state_count,
                "images": images, "validation": checks})
        self.assertEqual(_ticks(0, 100_000_000, 1, 3), 100_000_000)

    def test_unavailable_history_retains_measurement_and_counts(self):
        import sqlite3
        from unittest.mock import Mock, patch

        from lp_service.forecasts import forecast

        tuner = Mock()
        tuner.measurement.return_value = {"it_per_sec": 2}
        cfg = {"sample": {"prompts": []}}
        with patch("lp_service.forecasts.history", side_effect=sqlite3.OperationalError("busy")), \
                patch("lp_service.forecasts.output_space", return_value={"total_bytes": 20}), \
                patch("lp_service.forecasts.workload", return_value={"remaining": 7}), self.assertLogs():
            result = forecast(None, tuner, cfg, {"plan": {}, "estimates": {}}, {})
        self.assertEqual(result["source"], "probe")
        self.assertEqual(result["space"]["total_bytes"], 20)
        self.assertEqual(result["counts"]["remaining"], 7)

    def test_recent_history_limits_sql_work_before_reading_old_configs(self):
        import json
        import sqlite3
        from contextlib import closing, nullcontext
        from types import SimpleNamespace

        from lp_service.forecasts import history
        from lp_service.store import _SCHEMA

        cfg = {"components": {"base_model": "moss", "adapter": "lora"}, "lora": {}, "training": {},
               "runtime": {"device": "cpu"}, "data": {}, "sample": {"prompts": []}}
        ident = {"data": "same", "hashes": {}}
        record = json.dumps({"config": cfg, "identity": ident})
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript(_SCHEMA)
            for i in range(40):
                db.execute("""INSERT INTO runs (id,request,digest,created,updated,name,target,device,base_model,
                    adapter,status,plan,workflow,engine,start_step,result) VALUES(?,?,'',?,?,'n','t','cpu',?,
                    'lora',?,'{}','','',0,?)""",
                           (str(i), str(i), i, i, "moss" if i % 2 else "other", "succeeded" if i < 39 else "running",
                            json.dumps({"metrics": {"updated": i, "update_seconds": 1}})))
                db.execute("INSERT INTO submissions VALUES (?,?,?)", (str(i), record, ""))
            rows, exact = history(SimpleNamespace(connection=lambda: nullcontext(db)), cfg, ident)
            self.assertTrue(exact)
            self.assertEqual([r["rate"] for r in rows], list(range(37, 5, -2)))

    def test_private_cache_counts_each_encoding_once_and_includes_masks_and_prompts(self):
        from types import SimpleNamespace

        from lp_service.forecasts import cache_space

        model = SimpleNamespace(stride=8, cache_dtype=lambda key: "BF16" if key == "text" else "F32")
        row = dict(bucket=[64, 80], text="a", latents="b", mask="m", text_tokens=7)
        checked = SimpleNamespace(parts={"transformer": {"config": {"latent_channels": 4, "text_dim": 32}}},
                                  manifest={"samples": [row, row, {**row, "latents": "c"}],
                                            "conditions": {"0": {"text": "p"}, "1": row}},
                                  token_stats={"average": 3})
        result = cache_space(model, checked)
        self.assertEqual(result["bytes"], 8 * 10 * (4 * 2 + 1) * 4 + (7 + 3) * 32 * 2)
        self.assertTrue(result["text_estimated"])
        self.assertFalse(result["text_unknown"])

    def test_output_estimate_counts_slots_ema_and_mixed_sizes(self):
        cfg = {"output": {"parent": ".", "precision": "bf16"},
               "sample": {"width": 256, "height": 256,
                          "prompts": ["one", {"prompt": "two", "width": 128, "height": 256}]}}
        original = deepcopy(cfg)
        space = output_space(cfg, {"trainable": 100, "optimizer_bytes": 800, "ema_bytes": 400},
                             {"weights": 3, "states": 2, "images": 4})
        self.assertEqual(space["weights_bytes"], 600)
        self.assertEqual(space["states_bytes"], 3200)
        self.assertEqual(space["images_bytes"], 2 * (256 + 128) * 256 * 3)
        self.assertEqual(original, cfg)
