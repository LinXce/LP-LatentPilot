import itertools
import unittest
from copy import deepcopy

from lp_service.forecasts import _ticks, output_space, workload
from lp_trainer.plan import preview_due, save_due


class ForecastTests(unittest.TestCase):
    def test_disabled_sampler_keeps_the_schedule_without_counting_images(self):
        plan = dict(total_steps=4, steps_per_epoch=2)
        args = dict(save_every=0, save_every_epochs=0, checkpoint_every=-1,
                    checkpoint_every_epochs=-1, checkpoint_at_end=True, ema_window=0)
        sample = dict(prompts=["one", "two"], at_start=True, at_end=True, every_steps=1, every_epochs=1)
        cfg = dict(training=args, sample=sample, output={})
        legacy = workload(cfg, plan, 0)
        self.assertEqual(legacy["images"], 10)
        sample["enabled"] = False
        self.assertEqual(workload(cfg, plan, 0), {**legacy, "images": 0})
        for step in range(1, 5):
            self.assertFalse(preview_due(sample, step, step // 2, step % 2 == 0, 4))
        sample["enabled"] = True
        self.assertEqual(workload(cfg, plan, 0), legacy)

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

        from lp_service.forecasts import bucket_signature, history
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
            previous = {}
            store = SimpleNamespace(connection=lambda: nullcontext(db))
            rows, exact = history(store, cfg, ident, previous=previous)
            self.assertEqual((previous["id"], previous["changes"]), ("37", []))
            self.assertTrue(exact)
            self.assertEqual([r["rate"] for r in rows], list(range(37, 5, -2)))
            # The configured cap alone is insufficient to transfer speed or memory
            # between datasets. Identical legacy data still matched above.
            small = bucket_signature([dict(width=256, height=256, kept=2, batches=1)])
            large = bucket_signature([dict(width=512, height=512, kept=2, batches=1)])
            changed = dict(ident, data="other", buckets=large)
            self.assertEqual(history(store, cfg, changed), ([], False))
            db.execute("UPDATE submissions SET data=? WHERE id='37'",
                       (json.dumps({"config": cfg, "identity": dict(ident, buckets=small)}),))
            self.assertEqual(history(store, cfg, changed), ([], False))
            rows, exact = history(store, cfg, dict(changed, buckets=small))
            self.assertFalse(exact)
            self.assertEqual([r["rate"] for r in rows], [37])

    def test_bucket_cost_distinguishes_shapes_shares_and_microbatches_not_repetition(self):
        from lp_service.forecasts import bucket_signature

        a = dict(width=256, height=512, kept=6, batches=3)
        b = dict(width=512, height=256, kept=2, batches=1)
        dropped = dict(width=512, height=512, kept=0, batches=0)
        self.assertIsNone(bucket_signature([dropped]))
        key = bucket_signature([a, b])
        self.assertEqual(key, bucket_signature([dropped, dict(b, kept=4, batches=2),
                                                 dict(a, kept=12, batches=6)]))
        self.assertNotEqual(key, bucket_signature([b, dict(a, kept=4, batches=2)]))
        self.assertNotEqual(key, bucket_signature([a, dict(b, batches=2)]))
        self.assertNotEqual(bucket_signature([a]), bucket_signature([b]))

    def test_frozen_forward_matches_each_resolution_share_before_dropping_tails(self):
        from lp_service.forecasts import bucket_signature

        a = dict(width=256, height=512, raw=9, kept=8, batches=4)
        b = dict(a, width=512, height=256)
        key = bucket_signature([dict(a, preserve_raw=3), b])
        self.assertNotEqual(key, bucket_signature([a, b]))
        self.assertNotEqual(key, bucket_signature([a, dict(b, preserve_raw=3)]))
        self.assertNotEqual(key, bucket_signature([dict(a, preserve_raw=6), b]))
        self.assertEqual(key, bucket_signature([dict(a, raw=18, kept=16, batches=8, preserve_raw=6),
                                                dict(b, raw=18, kept=16, batches=8)]))

    def test_previous_comparison_excludes_paths_and_prompts_and_additive_defaults(self):
        from lp_service.previous import compare

        row = dict(id="id", name="n", status="succeeded", updated=9, dataset="before")
        before = {"runtime": {"cache_dir": "private-a"}, "training": {"max_steps": 3},
                  "sample": {"prompts": ["private-b"]}, "lora": {"rank": 4, "groups": [{}]}}
        after = {"runtime": {"cache_dir": "private-c", "adaptive_cache": False},
                 "training": {"max_steps": 7}, "lora": {"rank": 4, "groups": []},
                 "sample": {"prompts": ["private-d"]}}
        data = compare(row, before, after, {"data": "after", "hashes": {}}, {"private-e": "h"})
        self.assertEqual(data["changes"], [{"key": "training.max_steps", "before": 3, "after": 7}])
        self.assertTrue(data["changed_model"] and data["changed_data"] and data["changed_groups"])
        self.assertNotIn("private", repr(data))
        after["training"]["stages"] = [{"max_steps": 2, "targets": "attention"}]
        data = compare(row, before, after, {}, {})
        self.assertTrue(data["changed_stages"])
        self.assertEqual(data["changes"], [])
        after["lora"].update(block_lr=[dict(start=0, end=2, ratio=.5)])
        before["lora"].update(block_lr=["private-path"])
        data = compare(row, before, after, {}, {})
        self.assertEqual(data["changes"], [{"key": "lora.block_lr", "before": "格式异常", "after": "0–2 × 0.5"}])
        self.assertNotIn("private", repr(data))

    def test_inactive_cache_preferences_do_not_show_as_changed_training_parameters(self):
        from lp_service.previous import compare

        row = dict(id="id", name="n", status="succeeded", updated=9, dataset=None)
        for enabled in (True, False):
            old = {"runtime": dict(adaptive_cache=enabled, adaptive_cache_policy="memory")}
            new = {"runtime": dict(adaptive_cache=enabled, adaptive_cache_policy="balanced")}
            delta = compare(row, old, new, {}, {})["changes"]
            self.assertEqual(delta, [dict(key="runtime.adaptive_cache_policy", before="memory",
                                          after="balanced")] if enabled else [])

    def test_cache_policy_preserves_only_equivalent_history_and_resume_differences(self):
        from types import SimpleNamespace as NS
        from lp_service.forecasts import measured_key, profile
        from lp_service.previous import compare
        from lp_service.recovery import resume_changes

        row = dict(id="id", name="n", status="succeeded", updated=9, dataset=None)
        branch = NS(groups={"state": [{"origin": {"run_id": "id"}}]})
        for active in (False, True):
            old = dict(components={"adapter": "lora"}, lora={}, model={}, data={}, training={},
                       runtime={"adaptive_cache": active})
            store = NS(snapshot=lambda key: {"config": old})
            modes = set()
            for mode in ("speed", "balanced", "memory"):
                new = dict(old, runtime=dict(old["runtime"], adaptive_cache_policy=mode))
                changed = active and mode != "speed"
                modes.add(profile(new))
                self.assertEqual(profile(old) != profile(new), changed)
                self.assertEqual(measured_key(old) != measured_key(new), changed)
                changes = compare(row, old, new, {}, {})["changes"]
                key = "runtime.adaptive_cache_policy"
                self.assertEqual(changes, [dict(key=key, before="speed", after=mode)] if changed else [])
                resume = resume_changes(store, NS(cfg=new, branch=branch))
                self.assertEqual(resume, [dict(key=key)] if changed else [])
            self.assertEqual(len(modes), 3 if active else 1)
            self.assertEqual(old["runtime"], {"adaptive_cache": active})

    def test_muon_forecasts_keep_default_history_but_separate_changed_precision(self):
        from lp_service.forecasts import profile
        from lp_service.previous import compare

        old = dict(components={"adapter": "lora"}, lora={}, data={}, runtime={}, training={"optimizer": "muon"})
        row = dict(id="id", name="n", status="succeeded", updated=9, dataset="old")
        modes = set()
        for storage, compute in itertools.product(("fp32", "int8"), ("bf16", "fp32")):
            current = dict(old, training=dict(old["training"], muon_momentum_precision=storage,
                                              muon_orthogonalization_precision=compute))
            modes.add(profile(current))
            changes = compare(row, old, current, {}, {})["changes"]
            self.assertEqual(len(changes), int(storage != "fp32") + int(compute != "bf16"))
            self.assertEqual(profile(old) == profile(current), not changes)
        self.assertEqual(len(modes), 4)

    def test_change_of_duration_contract(self):
        import json
        from pathlib import Path

        from lp_service.previous import compare

        reference = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["forecasts"]["previous"]
        previous = {"training": {"max_steps": 4, "max_epochs": 0}}
        next_run = {"training": {"max_steps": 100, "max_epochs": 3}}
        actual = compare({**reference, "dataset": "same"}, previous, next_run, {"data": "same", "hashes": {}}, {})
        self.assertEqual(actual, reference)

    def test_ignore_inactive_step_default_when_both_runs_use_epochs(self):
        from lp_service.previous import compare

        row = dict(id="id", name="n", status="succeeded", updated=9, dataset="same")
        previous = {"training": {"max_steps": 100, "max_epochs": 3}}
        for epochs in (3, 5):
            current = {"training": {"max_steps": 50, "max_epochs": epochs}}
            actual = compare(row, previous, current, {"data": "same", "hashes": {}}, {})
            expected = [] if epochs == 3 else [dict(key="training.max_epochs", before=3, after=5)]
            self.assertEqual(actual["changes"], expected)

    def test_warmup_comparison_consolidates_units_but_preserves_disabling(self):
        from lp_service.previous import compare

        row = dict(id="id", name="n", status="succeeded", updated=9, dataset="same")

        def diff(old_steps, old_ratio, steps, ratio):
            previous = {"training": {"warmup_steps": old_steps, "warmup_ratio": old_ratio}}
            current = {"training": {"warmup_steps": steps, "warmup_ratio": ratio}}
            return compare(row, previous, current, {"data": "same", "hashes": {}}, {})["changes"]

        self.assertEqual(diff(1, 0., 0, .25), [
            dict(key="training.warmup_ratio", before_key="training.warmup_steps", before=1, after=.25)])
        self.assertEqual(diff(0, .25, 1, 0.), [
            dict(key="training.warmup_steps", before_key="training.warmup_ratio", before=.25, after=1)])
        self.assertEqual(diff(0, .25, 0, 0.), [dict(key="training.warmup_ratio", before=.25, after=0.)])
        self.assertEqual(diff(0, 0., 1, 0.), [dict(key="training.warmup_steps", before=0, after=1)])

    def test_changed_units_and_training_parameters_are_visible_without_private_paths(self):
        from lp_service.previous import compare

        row = dict(id="id", name="n", status="stopped", updated=9, dataset="same")
        before = {"training": {"max_steps": 10, "max_epochs": 0, "loss": "mse", "timestep": "moss"},
                  "data": {"resolution": 768, "prefix": "private-prefix"},
                  "lora": {"dropout": 0., "channel_mean": "private-mean"},
                  "runtime": {"ram_cache_mib": 200}}
        after = {"training": {"max_steps": 100, "max_epochs": 3, "loss": "huber", "timestep": "uniform"},
                 "data": {"megapixels": 1.2, "prefix": "private-new"},
                 "lora": {"dropout": .1, "channel_mean": "private-new"},
                 "runtime": {"ram_cache_mib": 512}}
        for left, right in ((before, after), (after, before)):
            result = compare(row, left, right, {"data": "same", "hashes": {}}, {})
            self.assertNotIn("private", repr(result))
            keys = [x["key"] for x in result["changes"]]
            self.assertEqual(len(keys), 6)
            self.assertTrue({"lora.dropout", "training.loss", "training.timestep", "runtime.ram_cache_mib"} <= set(keys))
            changes = [entry for entry in result["changes"] if "before_key" in entry]
            self.assertEqual(len(changes), 2)
            for item in changes:
                section, param = item["before_key"].split(".")
                self.assertEqual(item["before"], left[section][param])
                self.assertEqual(item["after"], right[section][item["key"].split(".")[1]])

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
        capped = output_space({**cfg, "training": {"checkpoint_keep": 2, "checkpoint_minutes": 10}},
                              {"trainable": 100, "optimizer_bytes": 800, "ema_bytes": 400},
                              {"weights": 3, "states": 45, "images": 4, "remaining": 90})
        self.assertEqual(capped["states_bytes"], 3 * 1600)
        self.assertTrue(capped["timed"])
        self.assertEqual(space["images_bytes"], 2 * (256 + 128) * 256 * 3)
        self.assertEqual(original, cfg)
