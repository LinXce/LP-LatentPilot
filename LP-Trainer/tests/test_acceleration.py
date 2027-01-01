"""Mode selection, memory budgets and reference math without a GPU."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from lp_trainer import config
from lp_trainer.components.moss_image.memory import MIB, prefetch_budget, retention, validate_int8
from lp_trainer.files import UserError
from lp_trainer.identity import execution_mode, settings_digest
from lp_trainer.models import cuda_ops
from lp_trainer.models.moss import MossDiT
from lp_trainer.models.paging import enable_prefetch
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math
from tests.fixtures import DIT


class ModeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        (self.base / "data").mkdir()

    def cfg(self, **kwargs):
        training = {"precision": kwargs.pop("precision", "bf16")}
        return config.parse({"schema_version": 1, "data": {"directory": "data"},
                             "runtime": kwargs, "training": training}, self.base)

    def test_mode_identity_and_legacy_configs(self):
        default = self.cfg()
        old = copy.deepcopy(default)
        self.assertEqual(old["runtime"].pop("compute_mode"), "deterministic")
        self.assertEqual(execution_mode(old), "deterministic-v2")
        self.assertEqual(settings_digest(default), settings_digest(old))
        ids = {settings_digest(default)}
        for mode in ("fast_bf16", "fast_int8"):
            cfg = self.cfg(compute_mode=mode)
            self.assertEqual(execution_mode(cfg), mode + "-v1")
            ids.add(settings_digest(cfg))
        self.assertEqual(len(ids), 3)

    def test_kernel_policy_validation_defaults_and_resume_identity(self):
        from lp_trainer.identity import snapshot_defaults

        for bad in ("force", 1, False, ""):
            with self.subTest(bad=bad), self.assertRaisesRegex(UserError, "kernel_mode"):
                self.cfg(kernel_mode=bad)
        for mode in ("deterministic", "fast_bf16", "fast_int8"):
            current = self.cfg(compute_mode=mode)
            old = copy.deepcopy(current)
            self.assertEqual(old["runtime"].pop("kernel_mode"), "auto")
            self.assertEqual(snapshot_defaults(old), current)
            self.assertEqual(settings_digest(current), settings_digest(old))
            hashes = {settings_digest(self.cfg(compute_mode=mode, kernel_mode=p))
                      for p in ("auto", "legacy", "experimental")}
            self.assertEqual(len(hashes), 1 if mode == "deterministic" else 3)
            self.assertNotIn("kernel_mode", old["runtime"])

    def test_resume_policy_hint_is_only_given_for_a_single_confirmed_mismatch(self):
        from lp_trainer.identity import training_identity, verify_identity

        cfg = self.cfg(compute_mode="fast_int8", kernel_mode="auto")
        changed = self.cfg(compute_mode="fast_int8", kernel_mode="experimental")
        stored = {**training_identity(cfg), "data": "0" * 64, "components": {"a": "b"}}
        with self.assertRaisesRegex(UserError, "runtime.kernel_mode.*auto"):
            verify_identity(stored, training_identity(changed), preflight=True, cfg=changed)
        self.assertEqual(changed["runtime"]["kernel_mode"], "experimental")
        changed["training"]["seed"] += 1
        with self.assertRaisesRegex(UserError, "settings"):
            verify_identity(stored, training_identity(changed), preflight=True, cfg=changed)

    def test_activation_budget_is_a_portable_execution_hint(self):
        from lp_trainer.components.memory import activation_budget
        from lp_trainer.identity import snapshot_defaults

        for name in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            for adapter in ("lora", "lokr"):
                def parse(cap, name=name, adapter=adapter):
                    return config.parse({
                        "schema_version": 1, "components": {"base_model": name, "adapter": adapter},
                        "data": {"directory": "data"}, "runtime": {"activation_cache_mib": cap},
                    }, self.base)

                with self.subTest(model=name, adapter=adapter):
                    old = parse(-1)
                    old["runtime"].pop("activation_cache_mib")
                    self.assertEqual(snapshot_defaults(old), parse(-1))
                    for bad in (-2, 1.2, True):
                        with self.assertRaisesRegex(UserError, "activation_cache_mib"):
                            parse(bad)
                    for cap, expected in ((-1, 544), (0, 0), (256, 256), (4096, 544)):
                        cfg = parse(cap)
                        self.assertEqual(settings_digest(cfg), settings_digest(old))
                        self.assertEqual(activation_budget(cfg["runtime"], 800 * MIB), expected * MIB)
                        self.assertEqual(activation_budget(cfg["runtime"], 100 * MIB), 0)

    def test_attention_retention_obeys_activation_cap_and_offload(self):
        from lp_trainer.components.anima.training import _modulation_bytes, _retain
        from lp_trainer.components.krea2.memory import retention as krea_retention
        from lp_trainer.components.krea2.spec import DEPTH

        plan = {"microbatch_token_rows": 4096}
        cfg = self.cfg(compute_mode="fast_bf16")
        spare = 8192 * MIB
        for cap in (0, 3, 48, 256, 1024, 4096):
            cfg["runtime"]["activation_cache_mib"] = cap
            blocks, cost = krea_retention(plan, cfg, 0, spare)
            self.assertLessEqual(cost, cap * MIB)
            self.assertEqual(bool(blocks), cap >= 256)
            self.assertLessEqual(krea_retention(plan, cfg, DEPTH - 1, spare)[0], 1)
            _, keep, extra = _retain(plan, cfg, 12, spare)
            self.assertLessEqual(extra, cap * MIB)
            self.assertLessEqual(keep, 12)
            if not cap:
                self.assertEqual(_modulation_bytes(cfg, 12, spare), 0)
        cfg["runtime"]["activation_offload"] = True
        self.assertEqual(krea_retention(plan, cfg, 0, spare), (0, 0))
        self.assertEqual(_retain(plan, cfg, 12, spare), (False, 0, 0))
        self.assertEqual(_modulation_bytes(cfg, 12, spare), 0)

    def test_reject_unknown_cpu_and_fp32_modes(self):
        with self.assertRaisesRegex(UserError, "compute_mode"):
            self.cfg(compute_mode="fast")
        for mode in ("fast_bf16", "fast_int8"):
            with self.assertRaisesRegex(UserError, "CUDA"):
                self.cfg(compute_mode=mode, device="cpu")
            with self.assertRaisesRegex(UserError, "BF16"):
                self.cfg(compute_mode=mode, precision="fp32")

    def test_packed_qkv_and_mixed_quantization(self):
        dit = dict(DIT, num_layers=1)
        entries = {f"model.diffusion_model.layers.0.proj.{name}.weight": {"format": "int8_tensorwise"}
                   for name in ("qkv", "o", "ffn_up_gate", "ffn_down")}
        part = {"config": dit, "quantization": entries}
        validate_int8(part, "native")
        key, _ = entries.popitem()
        with self.assertRaisesRegex(UserError, "base_storage"):
            validate_int8(part, "native")
        validate_int8(part, "int8")
        for fmt in ("fp8", "w4a8"):
            entries[key] = {"format": fmt}
            with self.assertRaisesRegex(UserError, "FP8"):
                validate_int8(part, "int8")
        for size in (44, 65536):
            with self.assertRaisesRegex(UserError, "维度"):
                validate_int8({"config": dict(dit, ffn_dim=size)}, "int8")

    def test_retention_respects_offload_and_headroom(self):
        cfg = self.cfg(compute_mode="fast_int8")
        dit = dict(DIT, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42)
        cfg["lora"].update(rank=32, blocks=[10, 41])
        plan = {"microbatch_token_rows": 4096}
        need = 11000 * MIB

        def choose(spare=3000, fused=True):
            return retention(plan, cfg, dit, need + spare * MIB, need, fused=fused)

        retain, keep, extra = choose()
        self.assertTrue(retain)
        self.assertGreater(keep, 0)
        self.assertLessEqual(extra, (3000 - 256) * MIB)
        self.assertEqual(choose(spare=256), (False, 0, 0))
        self.assertEqual(choose(fused=False)[:2], (True, 0))
        cfg["components"]["adapter"] = "lokr"
        cfg["lokr"] = {"blocks": []}
        self.assertEqual(choose()[:2], (True, 0))
        cfg["components"]["adapter"] = "lora"
        cfg["lora"]["dropout"] = 0.1
        self.assertEqual(choose()[:2], (True, 0))
        cfg["runtime"]["activation_offload"] = True
        self.assertEqual(choose(), (False, 0, 0))
        cfg["runtime"].update(activation_offload=False, compute_mode="deterministic")
        self.assertEqual(choose(), (False, 0, 0))
        cfg["runtime"]["compute_mode"] = "fast_bf16"
        cfg["training"]["gradient_checkpointing"] = False
        self.assertEqual(choose(), (False, 0, 0))

    def test_dora_charges_both_saved_projection_outputs_before_selecting_eager_blocks(self):
        from lp_trainer.components.moss_image.memory import attention_bytes, eager_prefix_bytes

        cfg = self.cfg(compute_mode="fast_int8", activation_cache_mib=7850, auto_checkpoint=True)
        dit = dict(dim=3072, ffn_dim=8192, num_heads=24, num_layers=42)
        plan = dict(microbatch_token_rows=4257, attention_rows=4288)
        opts = cfg["lora"]
        opts.update(rank=32, blocks=list(range(19, 42)))
        ordinary = eager_prefix_bytes(plan, opts, dit)
        self.assertEqual(retention(plan, cfg, dit, 15637413888, 6399793152, fused=True)[1], 17)
        opts["dora"] = True
        costs = eager_prefix_bytes(plan, opts, dit)
        self.assertEqual(costs[1] - ordinary[1], 4 * 4257 * (5 * 3072 + 2 * 8192))
        _, keep, budget = retention(plan, cfg, dit, 15637413888, 6399793152, fused=True)
        self.assertEqual(keep, 7)
        self.assertEqual(budget, 23 * attention_bytes(plan, dit) + costs[keep])
        self.assertLessEqual(budget, 7850 * MIB)
        self.assertGreater(23 * attention_bytes(plan, dit) + costs[keep + 1], 7850 * MIB)
        self.assertEqual(opts["blocks"], list(range(19, 42)))

    def test_grouped_dora_only_charges_selected_channels_on_their_own_blocks(self):
        from types import SimpleNamespace as NS
        from lp_trainer.components.moss_image.memory import eager_prefix_bytes, attention_bytes
        from lp_trainer.components.moss_image.training import MossSession

        dit = dict(dim=3072, ffn_dim=8192, num_heads=24, num_layers=42)
        plan = dict(microbatch_token_rows=4096)
        opts = dict(rank=32, groups=[dict(blocks=[38], targets="ffn"),
                                     dict(blocks=[40], targets="custom", projections=["q"])])
        common = eager_prefix_bytes(plan, opts, dit)
        opts.update(dora=True)
        costs = eager_prefix_bytes(plan, opts, dit)
        gate = 4 * 4096 * (16384 + 3072)
        self.assertEqual([a - b for a, b in zip(costs, common)], [0, gate, gate, gate + 4*4096*3072,
                                                                 gate + 4*4096*3072])
        attention = 4 * attention_bytes(plan, dit)
        model = NS(uncheckpointed_prefix=42, cached_gates=0, retain_attention=True, layers=[None] * 42)
        run = NS(cfg=dict(lora=opts), parts={"transformer": {"config": dit}})
        control = MossSession.activation_controls(NS(run=run, model=model, retention_plan=plan,
            _acceleration=dict(retained_blocks=4, retention_bytes=attention + costs[4])))
        self.assertEqual(control.reduced, attention + costs[2])

    def test_gate_retention_obeys_previous_budget_and_explicit_disables(self):
        from lp_trainer.components.moss_image.memory import gate_retention

        cfg = self.cfg(compute_mode="fast_int8")
        cfg["lora"].update(rank=32, blocks=list(range(10, 42)))
        dit = dict(DIT, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42)
        plan = {"microbatch_token_rows": 4417}

        def select(cap):
            cfg["runtime"]["activation_cache_mib"] = cap
            _, keep, budget = retention(plan, cfg, dit, 12000 * MIB, 0, fused=True)
            gates, cost = gate_retention(plan, cfg, dit, keep, budget)
            self.assertLessEqual(cost, budget)
            self.assertLessEqual(budget, cap * MIB)
            return gates

        self.assertEqual(select(0), 0)
        self.assertEqual(select(900), 0)
        self.assertTrue(0 < select(3000) < 32)
        self.assertEqual(select(6700), 32)
        self.assertEqual(select(12000), 0)
        for part, key, value in (("lora", "dropout", .1), ("lora", "mod_rank", 8),
                                 ("runtime", "activation_offload", True),
                                 ("runtime", "kernel_mode", "legacy"),
                                 ("runtime", "compute_mode", "fast_bf16"),
                                 ("training", "gradient_checkpointing", False)):
            with patch.dict(cfg[part], {key: value}):
                self.assertEqual(select(6700), 0, (part, key))

    def test_moss_multi_image_headroom_tracks_real_buckets_and_not_accumulation(self):
        from lp_trainer.components.moss_image.memory import batch_headroom, estimate

        dit = dict(DIT, dim=3072, ffn_dim=8192, num_heads=24, num_layers=42)
        samples = [{"bucket": [1024, 1024], "repeats": 2}]
        cfg = self.cfg(compute_mode="fast_int8", activation_cache_mib=7850, train_reserve_gib=4.5)
        cfg["lora"].update(rank=32, blocks=list(range(10, 42)))

        def budget(size, accumulation, dynamic=False):
            cfg["training"].update(batch_size=size, gradient_accumulation_steps=accumulation,
                                   dynamic_batch_size=dynamic, max_batch_tokens=5000 if dynamic else 0)
            plan = estimate(cfg, {"config": dit}, samples, 56623104, 161, 16)
            extra = retention(plan, cfg, dit, 14845 * MIB, 6100 * MIB, fused=True)[2]
            return batch_headroom(plan, cfg, dit), extra

        single = budget(1, 1)
        self.assertEqual(single[0], 0)
        self.assertEqual(budget(1, 4), single)
        multiple = budget(2, 1)
        self.assertGreater(multiple[0], 0)
        self.assertTrue(0 < multiple[1] < single[1] <= 7850 * MIB)
        self.assertLessEqual(sum(multiple), (14845 - 6100 - 256) * MIB)
        self.assertEqual(budget(2, 2), multiple)
        self.assertEqual(budget(4, 2), multiple)
        samples[0].update(budget_text=161, image_tokens=4096)
        self.assertEqual(budget(2, 1, True), single)
        samples[0]["repeats"] = 1
        self.assertEqual(budget(2, 1), single)
        cfg["training"].update(drop_last=True, batch_size=4)
        samples[0].update(repeats=3, bucket=(1536, 1536))
        samples.append({"bucket": (512, 512), "repeats": 4})
        plan = estimate(cfg, {"config": dit}, samples, 56623104, 161, 16)
        self.assertEqual(plan["additional_batch_rows"], 3 * (1024 + 161))
        self.assertEqual(plan["microbatch_token_rows"], 4 * (1024 + 161))
        samples.append({"bucket": (1536, 1536), "validation": True})
        plan = estimate(cfg, {"config": dit}, samples, 56623104, 161, 16)
        self.assertEqual(plan["microbatch_token_rows"], 9216 + 161)
        self.assertEqual(plan["additional_batch_rows"], 3 * (1024 + 161))

    def test_prefetch_never_spends_the_training_reserve(self):
        plan = {"layer_bytes": [100 * MIB] * 4, "checkpoint_host_bytes": 1000 * MIB}
        need = 6000 * MIB

        def budget(free=8000, host=5000, count=3):
            return prefetch_budget(plan, DIT, free * MIB, need, count, host * MIB)

        device, host, staged = budget()
        self.assertFalse(staged)
        self.assertEqual(host, 300 * MIB)
        self.assertGreaterEqual(device, 200 * MIB)
        self.assertLess(device, 201 * MIB)
        self.assertEqual(budget(count=1), (0, 0, False))
        self.assertEqual(budget(free=6455), (0, 0, False))
        # 2048 MiB safety + 1000 MiB checkpoints + 300 MiB resident sources
        # + two 128 MiB pinned slots. A rounded slot can exceed payload size.
        self.assertEqual(budget(host=3604), (device, 200 * MIB, True))
        self.assertEqual(budget(host=3603), (0, 0, False))
        self.assertEqual(budget(host=3247), (0, 0, False))

    def test_math_flags_restored_after_failure(self):
        prev = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        self.addCleanup(torch.use_deterministic_algorithms, prev, warn_only=warn)
        torch.use_deterministic_algorithms(True, warn_only=True)
        with training_math(False):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        with self.assertRaisesRegex(RuntimeError, "interrupted"), training_math(True):
            self.assertFalse(torch.are_deterministic_algorithms_enabled())
            raise RuntimeError("interrupted")
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())


class ReferenceTests(unittest.TestCase):
    def test_int8_row_and_scalar_scales_in_both_directions(self):
        gen = torch.Generator().manual_seed(17)
        weights = torch.randint(-125, 126, (64, 32), dtype=torch.int8, generator=gen)
        base = torch.randn((2, 16, 32), generator=gen).bfloat16()
        base[0, 0].zero_()
        grad = torch.randn((2, 16, 64), generator=gen).bfloat16()

        def reference(x, w):
            steps = x.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
            codes = (x / steps).round().clamp(-127, 127)
            return (codes @ w.float()) * steps

        def int_mm(a, b):
            return a.int() @ b.int()

        for rows in (1, 64):
            scale = torch.rand((rows,), generator=gen) * 0.03
            module = FrozenProjection(weights, scale=scale)
            module.kernels = {}
            x = base.clone().requires_grad_()
            with patch.object(torch, "_int_mm", int_mm, create=True):
                y = module(x)
                y.backward(grad)
            self.assertTrue(torch.equal(y, (reference(x.float(), weights.T) * scale).bfloat16()))
            self.assertTrue(torch.equal(x.grad, reference(grad.float() * scale, weights).bfloat16()))
            self.assertIsNone(module.weight.grad)
            module.eval()
            with patch.object(torch, "_int_mm", side_effect=AssertionError, create=True):
                self.assertEqual(module(base).shape, y.shape)

    def test_invalid_kernel_inputs_rejected_before_dispatch(self):
        with self.assertRaises(UserError):
            cuda_ops.PackedGate.apply(torch.zeros(1, 8), {})
        with self.assertRaises(UserError):
            cuda_ops.Rotate.apply(torch.zeros(1, 4, 24, 128), torch.zeros(1), torch.zeros(1), None)
        bad = FrozenProjection(torch.zeros(32, 32, dtype=torch.int8), scale=torch.ones(2))
        with self.assertRaises(UserError):
            cuda_ops.int8_product(torch.zeros(32, 32, dtype=torch.bfloat16), bad, False)

    def test_unavailable_pinned_memory_keeps_original_cpu_weights(self):
        model = MossDiT(DIT)
        for layer in model.layers:
            for name, projection in layer.proj.items():
                weight = torch.zeros_like(projection.weight, dtype=torch.int8)
                layer.proj[name] = FrozenProjection(weight, scale=torch.tensor(1.0))
        original = model.layers[0].proj["q"].weight
        warnings = []
        with patch.object(torch, "empty", side_effect=RuntimeError("allocation failed")):
            self.assertFalse(enable_prefetch(model, 2, torch.device("cuda"),
                                             lambda _, message: warnings.append(message)))
        self.assertIn("按需换入", warnings[0])
        self.assertIs(model.layers[0].proj["q"].weight, original)
        self.assertTrue(all(p.page is None for layer in model.layers for p in layer.proj.values()))

    def test_optional_compiler_fallback_reports_why(self):
        messages = []
        with patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)), \
                patch.object(cuda_ops, "_compile", side_effect=AttributeError("missing")):
            result = cuda_ops.build_kernels("cuda", False, lambda _, message: messages.append(message))
        self.assertFalse(result)
        self.assertIn("NVRTC", messages[0])
