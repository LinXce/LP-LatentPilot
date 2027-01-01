"""Exercise actual projections, not only CLI option parsing."""

import unittest

import torch

from lp_trainer.files import UserError
from lp_trainer.methods.init_options import check_basis, check_options
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.methods.svd import base_weight, initialize_matrix
from lp_trainer.models.quant import FrozenProjection, rotate_groups
from lp_trainer.optimization import make_optimizer


class Initialization(unittest.TestCase):
    def test_svd_removes_dc_and_loud_input_without_changing_the_base(self):
        for solver in ("exact", "randomized"):
            base = torch.nn.Linear(16, 32, bias=False)
            frozen = base.weight.detach().clone()
            layer = LoRALinear(base, 4, 4, "cpu", 0.)
            dc = torch.arange(16).float()
            rng = torch.get_rng_state()
            options = dict(svd_solver=solver, svd_drop_loud=2, svd_slice=1, svd_slice_count=2)
            initialize_matrix(layer, options, 0, mean=dc, stats=dc)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(torch.equal(frozen, base.weight))
            torch.testing.assert_close(layer.down @ dc, torch.zeros(4), atol=2e-5, rtol=0)
            self.assertEqual(layer.down[:, -2:].count_nonzero(), 0)
            torch.testing.assert_close(layer.down @ layer.down.T, torch.eye(4)/3, atol=5e-6, rtol=0)
            x = torch.randn(3, 16)
            torch.testing.assert_close(layer(x), base(x), rtol=0, atol=0)

    def test_slices_and_rotated_base(self):
        base = torch.nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            base.weight.copy_(torch.diag(torch.arange(8, 0, -1).float()))
        layer = LoRALinear(base, 2, 2, "cpu", 0.)
        initialize_matrix(layer, {"svd_solver": "exact", "svd_slice": 1}, 0)
        torch.testing.assert_close(layer.down, torch.eye(8)[2:4]/3**.5)
        q = torch.randint(-100, 100, (16, 16), dtype=torch.int8)
        frozen = FrozenProjection(q, scale=torch.ones(16), rotation=4, dtype=torch.float32)
        torch.testing.assert_close(base_weight(frozen, torch.device("cpu")), rotate_groups(q.float(), 4))

    def test_manual_vectors_checked_in_float32_before_loading_a_model(self):
        import tempfile
        from pathlib import Path

        from safetensors.torch import save_file

        from lp_trainer.methods.init_options import check_files

        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "examples.safetensors"
            layout = {"a": (3, 8), "b": (4, 8)}
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(dtype=dtype):
                    data = {"a": torch.arange(3, dtype=dtype), "b": torch.arange(-2, 2, dtype=dtype)}
                    save_file(data, file)
                    check_files({"channel_mean": str(file)}, layout)
                    with self.assertRaisesRegex(UserError, "channel_stats.*无效"):
                        check_files({"channel_stats": str(file)}, layout)
                    data["b"][2] = float("nan")
                    save_file(data, file)
                    with self.assertRaisesRegex(UserError, "channel_mean.*无效"):
                        check_files({"channel_mean": str(file)}, layout)
            save_file({"a": torch.full((3,), 1e120, dtype=torch.float64)}, file)
            with self.assertRaisesRegex(UserError, "无效统计值"):
                check_files({"channel_mean": str(file)}, {"a": layout["a"]})

    def test_invalid_windows_and_calibration(self):
        for bad in ({"svd_drop_loud": 3}, {"down_init": "weight_svd", "svd_slice_count": 1, "svd_slice": 1}):
            with self.assertRaises(UserError):
                check_options(bad)
        with self.assertRaises(UserError):
            check_basis({"down_init":"weight_svd_nodc", "svd_drop_loud": 4}, "q", (8, 16), 4)

    def test_batched_muon_agrees_with_torch(self):
        rng = torch.Generator().manual_seed(20)
        for nesterov, scale in ((True, "match_rms_adamw"), (False, "original")):
            x = [torch.nn.Parameter(torch.randn(shape, generator=rng))
                 for shape in [(4, 8), (4, 8), (9, 3), (3, 3)]]
            y = [torch.nn.Parameter(p.detach().clone()) for p in x]
            args = dict(optimizer="muon", learning_rate=0.001, weight_decay=0.1,
                        nesterov=nesterov, adjust_lr_fn=scale)
            a = make_optimizer(x, args)
            b = make_optimizer(y, dict(args, muon_batch=False))
            for _ in range(3):
                for p, q in zip(x, y, strict=True):
                    p.grad = torch.randn(p.shape, generator=rng)
                    q.grad = p.grad.clone()
                a.step()
                b.step()
                for p, q in zip(x, y, strict=True):
                    torch.testing.assert_close(a.state[p]["momentum_buffer"], b.state[q]["momentum_buffer"])
                    torch.testing.assert_close(p, q, atol=3e-6, rtol=0)
