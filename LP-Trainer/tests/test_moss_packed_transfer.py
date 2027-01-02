"""Per-image packed attention and one-input-ahead checkpoint transfers."""
import os
import unittest

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from lp_trainer.kernels.activation_transfer import ActivationTransfer
from lp_trainer.kernels.attention import Attention, sdpa
from lp_trainer.kernels.flash_varlen import FlashVarlen, pack_spec, packed_attention, verify
from lp_trainer.kernels.stats import dispatch_metrics
from lp_trainer.tuning import candidates, dispatch_issue


class PackedTraining(unittest.TestCase):
    def test_valid_spans_forward_backward_and_replay(self):
        lengths = (8, 5, 6)
        mask = (torch.arange(8) < torch.tensor(lengths)[:, None])[:, None, None]
        packed = pack_spec(mask, lengths)
        self.assertEqual(packed.offsets.dtype, torch.int32)
        self.assertEqual(packed.offsets.tolist(), [0, 8, 13, 19])
        self.assertEqual(packed.indices.tolist(), mask.flatten().nonzero().flatten().tolist())
        qkv = [torch.randn(3, 2, 8, 16, requires_grad=True) for _ in range(3)]
        grad = torch.randn_like(qkv[0]) * mask.transpose(-1, -2)

        def op(q, k, v, offsets, width):
            return torch.cat([F.scaled_dot_product_attention(
                *(x[a:b].transpose(0, 1) for x in (q, k, v))).transpose(0, 1)
                for a, b in zip(offsets[:-1], offsets[1:])])

        reference = F.scaled_dot_product_attention(*qkv, mask)
        result = checkpoint(lambda *qkv: packed_attention(op, *qkv, packed), *qkv, use_reentrant=False)
        torch.testing.assert_close(result, reference * mask.transpose(-1, -2))
        for a, b in zip(torch.autograd.grad(result, qkv, grad), torch.autograd.grad(reference, qkv, grad)):
            torch.testing.assert_close(a, b)
        self.assertIsNone(FlashVarlen(torch.device("cpu")).op)
        torch.testing.assert_close(sdpa(*qkv, packed, plan=Attention()), reference)

    def test_only_real_hits_can_win_and_offload_stays_opt_in(self):
        cfg = dict(components=dict(base_model="moss_image_base", adapter="lora"),
                   training=dict(batch_size=1, precision="bf16", gradient_checkpointing=True, muon_update="auto"),
                   runtime=dict(device="cuda", compute_mode="fast_int8", low_vram=False, auto_offload=True,
                                activation_offload=False, attention_backend="auto", activation_cache_mib=-1,
                                async_activation_offload=False, moss_flash_varlen=False))
        names = {"moss_flash_varlen", "async_activation_offload"}
        self.assertFalse(names & {c["id"] for c in candidates(cfg)})
        cfg["training"]["batch_size"] = 2
        cfg["runtime"]["activation_offload"] = True
        trials = {c["id"]: c for c in candidates(cfg)}
        for name in names:
            choice = trials[name]
            self.assertEqual(choice["changes"], {name: True})
            self.assertTrue(dispatch_issue(choice, {}, {}))
            stats = dict(execution=dispatch_metrics({name: dict(used=2, calls=3)}))
            self.assertFalse(dispatch_issue(choice, stats, {}))
            reverse = dict(changes={name: False})
            self.assertTrue(dispatch_issue(reverse, {}, {}))
            self.assertFalse(dispatch_issue(reverse, {}, stats))
        cfg["runtime"].update(async_activation_offload=True, moss_flash_varlen=True)
        self.assertNotIn("transfer", {c["id"] for c in candidates(cfg)})


    def test_representative_bucket_keeps_peak_and_different_lengths_without_mixing_roles(self):
        from lp_trainer.tuning import _different_lengths, caption_cost

        rows = [{"prompt": "long", "text_tokens": 10, "budget_text": 26},
                {"prompt": "alt", "caption_variants": [{"prompt": "short"}]},
                {"prompt": "regularization", "text_tokens": 24, "regularization": "preserve"},
                {"prompt": "longer", "caption_variants": [{"prompt": "x"}]}]
        self.assertEqual([caption_cost(r) for r in rows], [26, 5, 24, 6])
        def select(group):
            return _different_lengths(rows, group, [0, 0], lambda i: caption_cost(rows[i]))
        self.assertEqual(select([0, 0, 2, 3, 1]), [0, 3])
        self.assertEqual(select([0, 0, 2]), [0, 0])
        self.assertEqual(select([0, 0]), [0, 0])


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "optional CUDA test")
class TransferDevice(unittest.TestCase):
    def test_real_flash_provider(self):
        plan = FlashVarlen(torch.device("cuda"))
        if not plan.op:
            self.skipTest(plan.provider)
        self.assertTrue(verify(plan.op, torch.device("cuda")))

    def test_strided_ffn_slices_and_small_tail_release_the_backing_tensor(self):
        plan = ActivationTransfer(torch.device("cuda"), min_bytes=1024)
        source = torch.randn(2, 65, 32, device="cuda", requires_grad=True)
        with plan.context():
            saved = [plan.pack(x) for x in source.split(32, dim=1)]
        self.assertEqual(plan.calls, 3)
        self.assertTrue(all(s.host.is_pinned() and s.host.is_contiguous() for s in saved))
        for item, expected in zip(reversed(saved), reversed(source.split(32, dim=1)), strict=True):
            torch.testing.assert_close(plan.unpack(item), expected, atol=0, rtol=0)
        self.assertEqual(plan.hits, 2)
        plan.begin()
        with plan.context():
            result = torch.cat([checkpoint(torch.sin, x, use_reentrant=False)
                                for x in source.split(32, dim=1)], dim=1)
        grad, = torch.autograd.grad(result.sum(), source)
        torch.testing.assert_close(grad, source.cos())

    def test_pinning_failure_keeps_the_first_input_and_uses_ordinary_offload(self):
        from unittest.mock import patch

        messages = []
        plan = ActivationTransfer(torch.device("cuda"), min_bytes=1,
                                  emit=lambda _, **kw: messages.append(kw["message"]))
        x = torch.randn(32, device="cuda", requires_grad=True)
        with patch("torch.empty_like", side_effect=torch.cuda.OutOfMemoryError):
            first = plan.pack(x)
        self.assertTrue(plan.pageable)
        torch.testing.assert_close(plan.unpack(first), x)
        self.assertEqual(len(messages), 1)
        with plan.context():
            result = x.sin()
        torch.testing.assert_close(torch.autograd.grad(result.sum(), x)[0], x.cos())

    def test_shared_tensors_and_repeated_unpack(self):
        plan = ActivationTransfer(torch.device("cuda"))
        layers = [torch.randn(512, 512, device="cuda", requires_grad=True) for _ in range(4)]
        x = torch.randn_like(layers[0], requires_grad=True)

        def block(data, weight):
            return torch.sin(data) * weight

        ref = actual = x
        for weight in layers:
            ref = block(ref, weight)
            with plan.context():
                actual = checkpoint(block, actual, weight, use_reentrant=False)
        expected = torch.autograd.grad(ref.sum(), [x, *layers])
        for again in (True, False):
            for a, b in zip(torch.autograd.grad(actual.sum(), [x, *layers], retain_graph=again), expected):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertGreater(plan.hits, 0)
        self.assertLessEqual(plan.hits, plan.reads)
        plan.begin()
        self.assertIsNone(plan.last)
