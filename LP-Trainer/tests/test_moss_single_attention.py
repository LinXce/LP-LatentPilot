import os
import unittest

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lp_trainer.kernels.attention import Attention, sdpa
from lp_trainer.kernels.moss_attention import SingleAttention
from lp_trainer.models.attention import joint_scope, retain_joint_attention


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA")
class SingleTests(unittest.TestCase):
    def test_replay_and_long_tail(self):
        device = torch.device("cuda", torch.cuda.current_device())
        if torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
            self.skipTest("SM80+")
        gen = torch.Generator(device=device).manual_seed(1473)
        plan = Attention()
        branch = plan.single_plan = SingleAttention(device)
        self.assertIsNotNone(branch.kernels, branch.reason)

        def attend(*inputs):
            with joint_scope():
                return sdpa(*inputs, plan=plan)

        for n in (128, 231, 4179):
            with self.subTest(rows=n):
                args = tuple(torch.randn(1, n, 24, 128, device=device, generator=gen, dtype=torch.bfloat16)
                             .transpose(1, 2).requires_grad_() for _ in range(3))
                ref = F.scaled_dot_product_attention(*(x.float() for x in args))
                dy = torch.randn(ref.shape, device=device, generator=gen, dtype=torch.bfloat16)
                expected = torch.autograd.grad(ref, args, dy.float())
                out = checkpoint(attend, *args, use_reentrant=False, preserve_rng_state=False,
                                 context_fn=retain_joint_attention)
                actual = torch.autograd.grad(out, args, dy)
                for a, b in zip((out, *actual), (ref, *expected), strict=True):
                    self.assertLess(float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm()), .012)
        self.assertEqual(branch.used, 3)
        self.assertEqual(branch.replays, 3)
        q = args[0][:, :, :133].detach()
        self.assertIsNone(branch.attend(q.contiguous(), q, q))
        self.assertIsNone(branch.attend(q.expand(2, -1, -1, -1), q, q))
        self.assertEqual(branch.summary()["fallbacks"], {"layout": 2})
