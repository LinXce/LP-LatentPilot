import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from lp_service.errors import Problem
from lp_service.recovery import _change, advise, diagnose
from lp_service.store import Store


class RecoveryTests(unittest.TestCase):
    def test_memory_choices_honor_stage_and_kernel_requirements(self):
        from lp_service.recovery import _memory_options

        cfg = {"runtime": {"device": "cuda", "compute_mode": "fast_bf16", "vae_batch_size": 3,
                           "kernel_mode": "auto", "text_encoder_batch_size": 2},
               "training": {"gradient_checkpointing": True, "muon_update": "auto", "batch_size": 5},
               "components": {"base_model": "moss_image_base", "adapter": "lora"},
               "lora": {"rank_dropout": 0., "dropout": 0., "module_dropout": 0.}}

        def choices(stage):
            return {row["key"]: row["value"] for row in _memory_options(cfg, stage)}

        self.assertEqual(choices("cache-latents"), {"runtime.vae_encode_cpu": True, "runtime.vae_batch_size": 1})
        self.assertEqual(choices("cache-text"), {"runtime.text_encoder_batch_size": 1})
        self.assertEqual(choices("train")["training.batch_size"], 2)
        self.assertEqual(choices("train")["runtime.ffn_chunk_rows"], 512)
        cfg["training"]["gradient_checkpointing"] = False
        self.assertTrue(choices("train")["training.gradient_checkpointing"])
        self.assertNotIn("runtime.ffn_chunk_rows", choices("train"))
        cfg["components"]["adapter"] = "lokr"
        cfg["training"]["gradient_checkpointing"] = True
        self.assertNotIn("runtime.ffn_chunk_rows", choices("train"))
        self.assertEqual(cfg["training"]["batch_size"], 5)

    def test_specific_failures_take_priority_over_paths(self):
        for reason, text in [
            ("disk", "[Errno 28] No space left on device cache/model.bin"),
            ("host", "DefaultCPUAllocator: not enough memory"),
            ("engine", "排队后引擎已更新，请重新预检"),
            ("vram", "CUDA out of memory, Tried to allocate 16 GiB"),
            ("state", "保存点的数据游标与步数不一致"),
            ("cache", "文本缓存校验失败"),
            ("nonfinite", "梯度总范数出现非有限值，已停止更新"),
            ("dataset", "缺少文本标签"),
            ("model", "模型分件校验失败"),
            ("asset", "文件损坏"), ("path", "资源未绑定或类型不匹配"),
        ]:
            with self.subTest(reason=reason):
                self.assertEqual(diagnose(text)["kind"], reason)
        self.assertEqual(diagnose("out of memory", "cpu")["kind"], "host")
        self.assertIsNone(diagnose("cuda illegal memory access"))
        self.assertIsNone(diagnose("unknown input"))

    def test_normal_disk_stop_has_evidence_without_exception(self):
        with TemporaryDirectory() as temp:
            store = Store(Path(temp))
            store.get = Mock(return_value={"status": "stopped", "result": {"metrics": {"disk_guard": 1}}})
            advice = advise(store, Mock(), "fixture")
            self.assertEqual(advice["kind"], "disk")
            self.assertIn("预留保护", advice["evidence"])
            self.assertNotIn("change", advice)

    def test_cache_and_lr_proposals_are_not_written(self):
        cfg = {"runtime": {"device": "cuda"}, "training": {"learning_rate": 0.0001}}
        with TemporaryDirectory() as temp:
            store = Store(Path(temp))
            roots = Mock()
            roots.default_cache.return_value = Path(temp) / "empty"
            roots.reference.return_value = "@cache/new"
            self.assertEqual(_change("cache", cfg, roots)["value"], "@cache/new")
            self.assertFalse((Path(temp) / "empty").exists())
            self.assertNotIn("cache_dir", cfg["runtime"])
            self.assertEqual(_change("nonfinite", cfg, roots)["value"], 0.00005)
            self.assertEqual(cfg["training"]["learning_rate"], 0.0001)
            self.assertTrue(_change("vram", cfg, roots)["restart"])
            store.get = Mock(return_value={"status": "running"})
            with self.assertRaises(Problem):
                advise(store, roots, "fixture")
            store.get.return_value = {"status": "failed", "device": "cuda", "error": "CUDA out of memory"}
            store.snapshot = Mock(return_value={"config": cfg})
            advice = advise(store, roots, "fixture")
            self.assertTrue(advice["change"]["value"])
            store.get.return_value = {"status": "succeeded", "result": {"metrics": {"sample_errors": 1}}}
            self.assertEqual(advise(store, roots, "fixture")["kind"], "sample")
