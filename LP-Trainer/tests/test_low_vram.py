"""Low VRAM is an explicit placement policy, independent of precision and batch settings."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from lp_trainer import config
from lp_trainer.components.memory import activation_budget, device_space, place, prefetch_window
from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError
from lp_trainer.identity import settings_digest, snapshot_defaults
from lp_trainer.models import paging
from lp_trainer.models.encoders import place_text_layers
from lp_trainer.models.moss import JointBlock
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.models.weights import assign
from lp_trainer.offload import PagedUpdates
from lp_trainer.optimization import make_optimizer
from tests.fixtures import DIT


class Planning(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        (self.base / "data").mkdir()

    def raw(self, name="moss_image_base", adapter="lora"):
        return {
            "schema_version": 1, "components": {"base_model": name, "adapter": adapter},
            "data": {"directory": "data", "resolution": 1024},
            "training": {"batch_size": 2, "gradient_accumulation_steps": 3},
            "runtime": {"device": "cuda", "offload_blocks": 1, "auto_offload": False,
                        "activation_cache_mib": 64, "activation_offload": False, "vae_tiling": False},
        }

    def test_policy_is_opt_in_and_old_settings_keep_their_identity(self):
        for name in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            for adapter in ("lora", "lokr", "loha", "boft"):
                with self.subTest(model=name, adapter=adapter):
                    raw = self.raw(name, adapter)
                    regular = config.parse(raw, self.base)
                    old = copy.deepcopy(regular)
                    self.assertIs(old["runtime"].pop("low_vram"), False)
                    self.assertEqual(snapshot_defaults(old), regular)
                    self.assertEqual(settings_digest(regular), settings_digest(old))
                    raw["runtime"]["low_vram"] = True
                    before = copy.deepcopy(raw)
                    cfg = config.parse(raw, self.base)
                    self.assertEqual(raw, before)
                    self.assertNotEqual(settings_digest(regular), settings_digest(cfg))
                    default_placement = copy.deepcopy(cfg)
                    default_placement["runtime"].update(offload_blocks=0, train_reserve_gib=12., text_reserve_gib=9.)
                    self.assertEqual(settings_digest(cfg), settings_digest(default_placement))
                    for key in ("training", "data", adapter, "sample"):
                        self.assertEqual(cfg[key], regular[key])
                    r = cfg["runtime"]
                    self.assertEqual(r, {**regular["runtime"], "auto_offload": True, "low_vram": True,
                                         "activation_offload": True, "activation_cache_mib": 0, "vae_tiling": True})
                    model = REGISTRY.resolve(cfg).model
                    samples = [{"bucket": [1024, 1024], "repeats": 2}]
                    def estimate(c, model=model, samples=samples):
                        return model.estimate(c, {"transformer": {"config": DIT}}, samples, 3000, 32)
                    plain, low = estimate(regular), estimate(cfg)
                    self.assertEqual(plain["microbatch_token_rows"], low["microbatch_token_rows"])
                    self.assertEqual(plain["fixed_bytes"], low["fixed_bytes"] + low["conditioning_host_bytes"])
                    self.assertGreater(low["fixed_bytes"], 0)
                    self.assertEqual(low["resident_model_bytes"], low["fixed_bytes"])
                    self.assertEqual(low["optimizer_host_bytes"], low["optimizer_bytes"])
                    self.assertGreater(low["checkpoint_host_bytes"], 0)
                    self.assertEqual(low["activation_device_bytes"], 0)
                    self.assertLess(low["estimated_device_bytes"], plain["estimated_device_bytes"])
                    self.assertEqual(activation_budget(r, 2**40), 0)
                    for free in (None, 2**40, 1):
                        count, need = place(low, r, free)
                        self.assertEqual(count, len(low["layer_bytes"]))
                        self.assertEqual(need, low["estimated_device_bytes"])
                        self.assertEqual(prefetch_window(low, count, free, need, 2**40, 0), (0, 0, False))

    def test_capacity_budget_is_optional_in_workflows_and_checkpoints(self):
        for name in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            for adapter in ("lora", "lokr", "loha", "boft"):
                with self.subTest(model=name, adapter=adapter):
                    raw = self.raw(name, adapter)
                    old = config.parse(raw, self.base)
                    original = copy.deepcopy(old)
                    self.assertEqual(old["runtime"].pop("vram_budget_gib"), 0.0)
                    self.assertEqual(snapshot_defaults(old), original)
                    self.assertEqual(settings_digest(old), settings_digest(original))
                    model = REGISTRY.resolve(original).model
                    samples = [{"bucket": [1024, 1024], "repeats": 2}]
                    parts = {"transformer": {"config": DIT}}
                    raw["runtime"]["auto_offload"] = True
                    previous = 0
                    for gib in (21, 13, 6, 2.75):
                        raw["runtime"]["vram_budget_gib"] = gib
                        cfg = config.parse(raw, self.base)
                        for section in ("data", "training", adapter, "sample"):
                            self.assertEqual(cfg[section], original[section])
                        runtime = cfg["runtime"]
                        plan = model.estimate(cfg, parts, samples, 3000, 32)
                        self.assertEqual(plan["budget_device_bytes"], gib * 2**30)
                        off, need = place(plan, runtime, 64 * 2**30)
                        self.assertEqual(off, plan["offloaded_blocks"])
                        self.assertGreaterEqual(off, max(1, previous))
                        self.assertEqual(need, plan["estimated_device_bytes"])
                        self.assertEqual(need, plan["fixed_bytes"] + sum(plan["layer_bytes"][off:])
                                         + plan["reserve_bytes"])
                        self.assertTrue(need <= gib * 2**30 or off == len(plan["layer_bytes"]))
                        # A busier device may require even more paging. Never
                        # subtract layers already counted during preflight twice.
                        count, total = place(plan, runtime, 0)
                        self.assertEqual(count, len(plan["layer_bytes"]))
                        self.assertEqual(total, plan["fixed_bytes"] + plan["reserve_bytes"])
                        previous = off
                    raw["runtime"]["auto_offload"] = False
                    manual = config.parse(raw, self.base)
                    self.assertEqual(model.estimate(manual, parts, samples, 3000, 32)["offloaded_blocks"], 1)
                    raw["runtime"]["low_vram"] = True
                    compact = config.parse(raw, self.base)
                    self.assertNotIn("budget_device_bytes", model.estimate(compact, parts, samples, 3000, 32))

    def test_budget_uses_remaining_memory_and_respects_the_actual_device(self):
        cpu, cuda = torch.device("cpu"), torch.device("cuda")
        gib = 2**30
        runtime = {"device": "cuda", "vram_budget_gib": 6.0}
        with (patch("torch.cuda.mem_get_info", return_value=(10 * gib, 16 * gib)) as info,
              patch("torch.cuda.memory_reserved", return_value=gib) as reserved):
            self.assertEqual(device_space(cpu, runtime), (None, None))
            info.assert_not_called()
            self.assertEqual(device_space(cuda, {}), (10 * gib, 10 * gib))
            reserved.assert_not_called()
            self.assertEqual(device_space(cuda, runtime), (10 * gib, 5 * gib))
            info.return_value = (2 * gib, 16 * gib)
            self.assertEqual(device_space(cuda, runtime), (2 * gib, 2 * gib - 2 * gib // 10))
            info.return_value = (23 * gib, 24 * gib)
            self.assertEqual(device_space(cuda, {"vram_budget_gib": 32}), (23 * gib, 21.5 * gib))
            info.return_value = (2 * gib, 16 * gib)
            reserved.return_value = 7 * gib
            self.assertEqual(device_space(cuda, runtime), (2 * gib, 0))
            self.assertEqual(device_space(cuda, dict(runtime, low_vram=True)), (2 * gib, 2 * gib))

    def test_cpu_vae_preserves_legacy_cache_keys_and_only_rebinds_latents(self):
        parts = {k: {"digest": k} for k in ("vae", "tokenizer", "text_encoder", "transformer")}
        for name in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            for adapter in ("lora", "lokr", "loha", "boft"):
                with self.subTest(model=name, adapter=adapter):
                    cfg = config.parse(self.raw(name, adapter), self.base)
                    model = REGISTRY.resolve(cfg).model
                    old = copy.deepcopy(cfg)
                    self.assertIs(old["runtime"].pop("vae_encode_cpu"), False)
                    self.assertEqual(snapshot_defaults(old), cfg)
                    self.assertEqual(settings_digest(old), settings_digest(cfg))
                    before = model.cache_keys(cfg, parts)
                    self.assertEqual(model.cache_keys(old, parts), before)
                    cfg["runtime"]["vae_encode_cpu"] = True
                    after = model.cache_keys(cfg, parts)
                    self.assertNotEqual(before.latents, after.latents)
                    self.assertEqual((before.text, before.mask), (after.text, after.mask))
                    self.assertNotEqual(settings_digest(old), settings_digest(cfg))
                    cfg["runtime"]["device"] = "cpu"
                    native_cpu = copy.deepcopy(cfg)
                    native_cpu["runtime"]["vae_encode_cpu"] = False
                    self.assertEqual(settings_digest(native_cpu), settings_digest(cfg))
                    self.assertEqual(model.cache_keys(native_cpu, parts).latents, after.latents)

    def test_invalid_modes_and_invalid_inactive_values_are_rejected(self):
        for overrides, key in (({"device": "cpu"}, "CUDA"), ({"low_vram": 1}, "low_vram"),
                               ({"vae_encode_cpu": 1}, "vae_encode_cpu"),
                               ({"vram_budget_gib": -0.5}, "vram_budget_gib"),
                               ({"vram_budget_gib": True}, "vram_budget_gib"),
                               ({"vram_budget_gib": float("nan")}, "vram_budget_gib"),
                               ({"activation_cache_mib": -3}, "activation_cache_mib")):
            raw = self.raw()
            raw["runtime"].update({"low_vram": True, **overrides})
            with self.assertRaisesRegex(UserError, key):
                config.parse(raw, self.base)
        raw = self.raw()
        raw["runtime"]["low_vram"] = True
        raw["training"]["gradient_checkpointing"] = False
        with self.assertRaisesRegex(UserError, "梯度重算"):
            config.parse(raw, self.base)


class Streaming(unittest.TestCase):
    def setUp(self):
        self.events = []

    def emit(self, name, **data):
        self.events.append((name, data))

    def test_direct_transfer_rejects_pin_pressure_and_survives_pin_failure(self):
        for free in (0, 2**40):
            projections = nn.ModuleList([
                FrozenProjection(torch.ones(16, 8, dtype=torch.int8), scale=torch.ones(16)),
                FrozenProjection(torch.ones(8, 16)),
                FrozenProjection(torch.ones(8, 16), embedding=True),
            ])
            weights = [p.weight for p in projections]
            with patch.object(paging, "available_host_bytes", return_value=free), \
                    patch.object(paging, "_TransferBuffers", side_effect=RuntimeError("pin unavailable")) as pin:
                paging.enable_direct(projections, torch.device("cpu"), {}, self.emit)
            self.assertEqual(pin.call_count, int(bool(free)))
            self.assertEqual([p.low_vram for p in projections], [True, True, False])
            self.assertTrue(all(p.weight is w and p.page is None
                                for p, w in zip(projections, weights, strict=True)))
            self.assertEqual(self.events[-1][0], "low_vram")
            self.assertEqual(self.events[-1][1]["pinned_bytes"], 0)
            self.assertEqual(self.events[-1][1]["scale_bytes"], 64)
            self.assertFalse(self.events[-1][1]["pin_checkpoints"])

    def test_text_is_streamed_even_when_the_device_has_spare_memory(self):
        layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        with patch.object(torch.cuda, "mem_get_info", side_effect=AssertionError):
            place_text_layers(layers, torch.device("cuda"), {"low_vram": True}, self.emit)
        self.assertEqual(self.events, [("text_encoder", {"layers": 2, "offloaded": 2})])
        self.assertTrue(all(p.device.type == "cpu" for p in layers.parameters()))

    def test_text_residency_counts_existing_weights_and_text_reserve_once(self):
        layers = nn.ModuleList([nn.Linear(8, 8, bias=False) for _ in range(3)])
        runtime = {"vram_budget_gib": 6.0, "text_reserve_gib": 3.0}
        # Exactly one 8 x 8 FP32 matrix fits after fusion and scratch space.
        with (patch.object(torch.cuda, "mem_get_info", return_value=(12 * 2**30, 16 * 2**30)),
              patch.object(torch.cuda, "memory_reserved", return_value=3 * 2**30 - 256),
              patch.object(nn.Linear, "to", autospec=True) as move):
            device = torch.device("cuda")
            place_text_layers(layers, device, runtime, self.emit)
            move.assert_called_once_with(layers[0], device)
        self.assertEqual(self.events, [("text_encoder", {"layers": 3, "offloaded": 2})])

    def test_split_checkpoints_preserve_dropout_inputs_and_all_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(710)
            block = JointBlock(32, 2, 48)
            block.proj["ffn_down"] = nn.Sequential(nn.Dropout(.2), block.proj["ffn_down"])
            block.proj["o"] = nn.Sequential(nn.Dropout(.15), block.proj["o"])
            x = torch.randn(2, 17, 32, requires_grad=True)
            mod = torch.randn(2, 6, 32, requires_grad=True)
            a = torch.randn(2, 17, 1, 8)
            args = x, (a.cos(), a.sin()), mod, None
            dy = torch.randn_like(x)
            targets = x, mod, *block.parameters()
            rng = torch.get_rng_state()
            ref = checkpoint(block, *args, use_reentrant=False)
            grads = torch.autograd.grad(ref, targets, dy)
            after = torch.get_rng_state()
            torch.set_rng_state(rng)
            out = block(*args, split_rng=True)
            self.assertTrue(torch.equal(out, ref))
            for got, expected in zip(torch.autograd.grad(out, targets, dy), grads, strict=True):
                torch.testing.assert_close(got, expected, atol=0, rtol=0)
            self.assertTrue(torch.equal(torch.get_rng_state(), after))


def compare_updates(case, device):
    from lp_trainer.core import update
    from lp_trainer.gradients import Gradients

    class Session:
        def __init__(self, params):
            self.params = params

        def loss(self, reader, indices, generator):
            x, y, z = self.params.values()
            return ((reader[indices] @ x @ y + reader[indices] @ z).square()).mean()

    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
        torch.manual_seed(284)
        data = torch.randn(8, 24, device=device)
        for kind, batch in (("adamw", True), ("lion", True), ("muon", True), ("muon", False)):
            args = {"optimizer": kind, "learning_rate": .0001, "weight_decay": .02,
                    "max_grad_norm": .7, "muon_batch": batch}
            shapes = {"x.down": (24, 16), "y.up": (16, 16), "z.down": (24, 16)}
            params = {name: nn.Parameter(torch.randn(*shape, device=device)) for name, shape in shapes.items()}
            others = {k: nn.Parameter(p.detach().clone()) for k, p in params.items()}
            def make(p, args=args):
                return make_optimizer([{"params": [p["x.down"], p["z.down"]]}, {"params": [p["y.up"]], "lr": .0002}],
                                      args, fused=device.type == "cuda")
            resident, host = make(params), make(others)
            paged = PagedUpdates(lambda *a, **kw: None)
            groups = host.param_groups
            for indices in ([[0, 1], [2, 3], [4]], [[5, 6, 7]]):
                def run(p, optimizer, offload, args=args, indices=indices):
                    watch = Gradients(p, 2)
                    result = update(Session(p), p, optimizer, args, data, indices, device, None,
                                    monitor=watch, offload=offload)
                    return result, watch.after()
                reference = run(params, resident, None)
                clipped = {}
                def record(opt, *_, clipped=clipped):
                    for p in opt.param_groups[0]["params"]:
                        clipped[p] = p.grad.clone()
                hook = host.register_step_pre_hook(record)
                actual = run(others, host, paged)
                hook.remove()
                case.assertEqual(actual, reference)
                case.assertIs(host.param_groups, groups)
                for k, p in params.items():
                    q = others[k]
                    case.assertTrue(torch.equal(p, q))
                    case.assertIsNone(q.grad)
                    case.assertTrue(torch.equal(p.grad, clipped[q]))
                    case.assertEqual(set(resident.state[p]), set(host.state[q]))
                    for key, value in resident.state[p].items():
                        case.assertTrue(torch.equal(value.cpu(), host.state[q][key].cpu()))


class StateTests(unittest.TestCase):
    def test_short_microbatches_clipping_monitors_and_parameter_groups(self):
        compare_updates(self, torch.device("cpu"))

    def test_partial_gradients_and_failed_backwards_remove_temporary_hooks(self):
        p = nn.Parameter(torch.ones(4))
        q = nn.Parameter(torch.ones(4))
        store = PagedUpdates(lambda *a, **kw: None)
        with store.capture([p, p, q]) as saved:
            (p * 3).sum().backward()
            self.assertIsNone(p.grad)
            (p * 7).sum().backward()
        self.assertIsNone(p.grad)
        self.assertTrue(torch.equal(saved.tensors[p], torch.full_like(p, 10.)))
        self.assertNotIn(q, saved.tensors)
        self.assertIsNone(q.grad)
        p.grad = None
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with store.capture([p]):
                (p * 2).sum().backward()
                raise RuntimeError("stop")
        p.sum().backward()
        self.assertTrue(torch.equal(p.grad, torch.ones_like(p)))

    def test_nonfinite_last_group_rejected_before_any_update(self):
        p, q = (nn.Parameter(torch.ones(4)) for _ in range(2))
        opt = torch.optim.AdamW([{"params": [p]}, {"params": [q]}])
        store = PagedUpdates(lambda *_a, **_kw: None)
        with store.capture([p, q]) as saved:
            p.sum().backward()
            (q * float("nan")).sum().backward()
        with self.assertRaisesRegex(RuntimeError, "非有限"):
            store.step(opt, [p, q], saved, 1.)
        self.assertEqual(opt.state, {})
        self.assertTrue(torch.equal(p, torch.ones_like(p)))

    def test_partially_used_parameters_keep_global_norm_and_skip_unused(self):
        p, q, unused = (nn.Parameter(torch.ones(4)) for _ in range(3))
        opt = torch.optim.AdamW([p, q, unused])
        store = PagedUpdates(lambda *_a, **_kw: None)
        with store.capture([p, q, unused]) as saved:
            (p * 3).sum().backward()
            (q * 4).sum().backward()
        norm = store.step(opt, [p, q, unused], saved, 1.)
        self.assertEqual(norm.item(), 10.)
        self.assertNotIn(unused, opt.state)
        self.assertIsNone(p.grad)
        self.assertIsNone(q.grad)

    def test_update_batches_and_restore_on_step_failure(self):
        small = nn.Parameter(torch.zeros(32))
        large = nn.Parameter(torch.zeros(2**21))
        opt = torch.optim.AdamW([small, large])
        store = PagedUpdates(lambda *a, **kw: None)
        with store.capture([small, large]) as saved:
            (small.sum() + large.sum()).backward()
        self.assertEqual([len(batch) for batch in store._batches(opt, [small, large])], [1, 1])
        groups = opt.param_groups
        with patch.object(opt, "step", side_effect=RuntimeError("step failed")):
            with self.assertRaisesRegex(RuntimeError, "step failed"):
                store.step(opt, [small, large], saved, 1.)
        self.assertIsNone(small.grad)
        self.assertIsNone(large.grad)
        self.assertIs(opt.param_groups, groups)
        self.assertEqual(len(groups[0]["params"]), 2)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
class DevicePaging(unittest.TestCase):
    def test_mixed_groups_monitor_and_short_accumulation_match_on_cuda(self):
        compare_updates(self, torch.device("cuda"))

    def test_large_gradients_use_one_global_clip_across_device_batches(self):
        # Several real projection shapes including an individually oversized
        # matrix. First and last updates have different staging group sizes.
        shapes = [(16, 4096), (16384, 128), (128, 3072), (3072, 96), (16384, 129)]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(913)
            reference = [nn.Parameter(torch.randn(*shape, device="cuda")) for shape in shapes]
            params = [nn.Parameter(p.detach().clone()) for p in reference]
            baseline, opt = [torch.optim.AdamW(ps, lr=.003, fused=True) for ps in (reference, params)]
            for pin in (True, False):
                store = PagedUpdates(lambda *_a, **_kw: None, pin=pin)
                with store.capture(params) as saved:
                    for p, q in reversed(list(zip(reference, params, strict=True))):
                        p.grad = torch.randn_like(p)
                        q.backward(p.grad)
                expected = torch.nn.utils.clip_grad_norm_(reference, .4, error_if_nonfinite=True)
                baseline.step()
                visits = []
                def check(group, *_args, visits=visits):
                    current = group.param_groups[0]["params"]
                    visits.append(len(current))
                    for p, q in zip(reference, params, strict=True):
                        if any(q is v for v in current):
                            self.assertTrue(torch.equal(p.grad, q.grad))
                        else:
                            self.assertIsNone(q.grad)
                hook = opt.register_step_pre_hook(check)
                norm = store.step(opt, params, saved, .4)
                hook.remove()
                self.assertEqual(visits, [1, 1, 2, 1])
                self.assertEqual(norm.item(), expected.item())
                self.assertFalse(saved.tensors)
                for p, q in zip(reference, params, strict=True):
                    self.assertTrue(torch.equal(p, q))
                    self.assertIsNone(q.grad)
                    self.assertTrue(torch.equal(baseline.state[p]["exp_avg"].cpu(), opt.state[q]["exp_avg"]))

    def test_bounded_transfers_do_not_reuse_pinned_memory_while_dma_is_active(self):
        device = torch.device("cuda", torch.cuda.current_device())
        layers = nn.ModuleList([FrozenProjection(torch.full((128, 128), i, dtype=torch.int8),
                                                scale=torch.ones(128)) for i in range(12)])
        originals = [m.weight for m in layers]
        events = []
        with patch.object(paging, "available_host_bytes", return_value=2**40):
            paging.enable_direct(layers, device, {}, lambda kind, **kw: events.append(kw))
        self.assertEqual(events[-1]["pinned_bytes"], 3 * 128**2)
        order = [*layers, *reversed(layers), *layers]
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            result = [p.stored_weight(device) for p in order]
            torch.cuda.current_stream().synchronize()
        for p, weight in zip(order, result, strict=True):
            self.assertTrue(torch.equal(p.weight, weight.cpu()))
        for p, weight in zip(layers, originals, strict=True):
            self.assertIs(p.weight, weight)
            self.assertTrue(p.scale.is_cuda)

    def test_gradient_copy_falls_back_if_locked_pages_are_unavailable(self):
        messages = []
        store = PagedUpdates(lambda kind, **kw: messages.append(kind))
        p = nn.Parameter(torch.ones(5, device="cuda"))
        make = torch.empty_like

        def plain(*args, **kw):
            if kw.get("pin_memory"):
                raise RuntimeError("no pin")
            return make(*args, **kw)

        with patch.object(torch, "empty_like", plain), store.capture([p]) as saved:
            p.sum().backward()
            (p * 3).sum().backward()
        self.assertEqual(messages, ["warning"])
        self.assertTrue(torch.equal(saved.tensors[p], torch.full_like(p, 4., device="cpu")))
        self.assertIsNone(p.grad)

    def test_svd_uses_cpu_workspace_and_returns_basis_to_cuda(self):
        from lp_trainer.methods import svd
        from lp_trainer.methods.lora import LoRALinear

        device = torch.device("cuda", torch.cuda.current_device())
        frozen = FrozenProjection(torch.randint(-100, 100, (32, 16), dtype=torch.int8),
                                  scale=torch.ones(32), rotation=4)
        layer = LoRALinear(frozen, 4, 4, device, 0.)
        options = {"down_init": "weight_svd", "svd_solver": "exact", "svd_slice": 0}
        events = []
        run = SimpleNamespace(cfg={"runtime": {"low_vram": True}, "training": {"seed": 1}, "lora": options},
                              emit=lambda name, **kw: events.append(kw), stopping=lambda: False)
        with patch.object(svd, "moments", return_value={}), patch.object(svd, "right_basis", wraps=svd.right_basis) as basis:
            svd.initialize_svd(run, None, None, {"layer": layer}, device)
        self.assertEqual(basis.call_args.args[0].device.type, "cpu")
        self.assertEqual(events[0]["solver_device"], "cpu")
        self.assertTrue(layer.down.is_cuda)
        torch.testing.assert_close(layer.down.norm(dim=1), torch.full((4,), 3**-.5, device=device))

    def test_row_streamed_dense_matrix_preserves_full_linear_and_tail(self):
        device = torch.device("cuda", torch.cuda.current_device())
        weights = torch.randint(-110, 110, (4097, 4096), dtype=torch.int8)
        original = weights.clone()
        for scale in (torch.rand(1), torch.rand(4097)):
            layer = FrozenProjection(weights, scale=scale, rotation=256)
            x = torch.randn(11, 4096, device=device, dtype=torch.bfloat16, requires_grad=True)
            y = layer(x)
            grad = torch.randn_like(y)
            expected = torch.autograd.grad(y, x, grad)[0]
            ref = layer.matrix(device, torch.bfloat16)
            paging.enable_direct(layer, device, {}, lambda *args, **kwargs: None)
            with patch.object(layer, "_transfer", wraps=layer._transfer) as transfers:
                self.assertTrue(torch.equal(layer.matrix(device, torch.bfloat16), ref))
                self.assertEqual([c.args[0].size(0) for c in transfers.call_args_list], [2048, 2048, 1])
            got = layer(x)
            self.assertTrue(torch.equal(y, got))
            self.assertTrue(torch.equal(expected, torch.autograd.grad(got, x, grad)[0]))
            self.assertTrue(torch.equal(weights, original))

    def test_streamed_qwen_keeps_dense_and_packed_projections_on_host(self):
        device = torch.device("cuda", torch.cuda.current_device())
        packed = torch.randint(0, 256, (32, 16), dtype=torch.uint8)
        quant = FrozenProjection(packed, scale=torch.rand(32), relative=torch.rand(32, 2),
                                 levels=torch.arange(-8, 8))
        layer = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 32), quant).requires_grad_(False).eval()
        baseline = copy.deepcopy(layer).to(device)
        reference = layer[1].weight
        layers = nn.ModuleList([layer])
        place_text_layers(layers, device, {"low_vram": True}, lambda *_a, **_kw: None)
        self.assertIs(layer[1].weight, reference)
        seen = []
        for part in layer:
            part.register_forward_pre_hook(lambda m, _x: seen.append(m.weight.device.type))
        with torch.inference_mode():
            for _ in range(2):
                x = torch.randn(23, 32, device=device)
                self.assertTrue(torch.equal(layers[0](x), baseline(x)))
        self.assertEqual(seen, ["cuda", "cpu", "cpu"] * 2)
        self.assertTrue(all(v.device.type == "cpu" for v in layer.state_dict().values()))

    def test_w4a8_uneven_rows_and_scale_broadcast(self):
        device = torch.device("cuda", torch.cuda.current_device())
        packed = torch.randint(0, 256, (1025, 1024), dtype=torch.uint8)
        for scale in (torch.tensor([.25]), torch.rand(1025)):
            layer = FrozenProjection(packed, scale=scale, relative=torch.rand(1025, 16),
                                     levels=torch.arange(-8, 8))
            expected = layer.matrix(device, torch.bfloat16)
            layer.low_vram = True
            self.assertTrue(torch.equal(expected, layer.matrix(device, torch.bfloat16)))
            self.assertEqual(layer.weight.device.type, "cpu")

    def test_biased_conditioning_and_text_stay_on_host_between_calls(self):
        device = torch.device("cuda", torch.cuda.current_device())
        ref = nn.Sequential(nn.Linear(16, 8), nn.Linear(8, 4)).requires_grad_(False).to(device)
        with torch.device("meta"):
            model = nn.Sequential(nn.Linear(16, 8), nn.Linear(8, 4))
        items = ((k, v.cpu(), 0, {}) for k, v in ref.state_dict().items())
        assign(model, {}, "transformer", device=device, items=items, stream_if=lambda n: n == "0")
        self.assertEqual(model[0].weight.device.type, "cpu")
        self.assertTrue(model[1].weight.is_cuda)
        for _ in range(2):
            x = torch.randn(7, 16, device=device, requires_grad=True)
            output = model(x)
            target = ref(x)
            self.assertTrue(torch.equal(output, target))
            self.assertTrue(torch.equal(torch.autograd.grad(output.sum(), x)[0],
                                        torch.autograd.grad(target.sum(), x)[0]))
            self.assertFalse(model[0].bias.is_cuda)
        layers = nn.ModuleList([nn.Linear(16, 8)])
        layers[0].load_state_dict(ref[0].state_dict())
        place_text_layers(layers, device, {"low_vram": True}, lambda *a, **kw: None)
        with torch.inference_mode():
            self.assertTrue(torch.equal(layers[0](x), ref[0](x)))
            self.assertFalse(next(layers.parameters()).is_cuda)

    def test_adamw_lion_and_muon_updates_match_resident_slots(self):
        for kind, fused in (("adamw", False), ("adamw", True), ("lion", False), ("muon", False)):
            with self.subTest(optimizer=kind, fused=fused):
                args = {"optimizer": kind, "learning_rate": 0.0001, "weight_decay": .01}
                p = nn.Parameter(torch.randn(32, 16, device="cuda"))
                q = nn.Parameter(p.detach().clone())
                resident = make_optimizer([p], args, fused=fused)
                host = make_optimizer([q], args, fused=fused)
                paged = PagedUpdates(lambda *a, **kw: None)
                for _ in range(3):
                    p.grad = torch.randn_like(p)
                    with paged.capture([q]) as saved:
                        q.backward(p.grad)
                    resident.step()
                    paged.step(host, [q], saved, float("inf"))
                    self.assertTrue(torch.equal(p, q))
                    self.assertTrue(host.state[q])
                    for key, v in host.state[q].items():
                        other = resident.state[p][key]
                        self.assertEqual(v.device.type, "cpu" if v.ndim else other.device.type)
                        self.assertTrue(torch.equal(v.cpu(), other.cpu()))
