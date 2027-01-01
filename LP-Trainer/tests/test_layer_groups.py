"""Projection ownership, LoRA+ rates, alternate ranks and frozen biases."""

import unittest
from types import SimpleNamespace

import torch

from lp_trainer.components.adapters.lora import LORA
from lp_trainer.components.moss_image.policy import first_adapted, max_rank, resolve_layout, validate_groups
from lp_trainer.files import UserError
from lp_trainer.models.moss import MossDiT
from lp_trainer.optimization import make_optimizer
from tests.fixtures import DIT


class GroupTests(unittest.TestCase):
    def test_group_ownership_shapes_and_update_multipliers(self):
        opts = dict(rank=4, alpha=8., up_lr_ratio=2., dropout=0., mod_rank=1, mod_alpha=0.,
                    groups=[dict(blocks=[1], targets="qv", learning_rate=0.000025),
                            dict(blocks=[1], targets="ffn", rank=2, alpha=5.)])
        args = dict(learning_rate=0.0001, optimizer="adamw", weight_decay=0.)
        layout = resolve_layout(DIT, opts, args["learning_rate"])
        LORA.check_layout(opts, layout, None)
        model = MossDiT(DIT)
        run = SimpleNamespace(cfg=dict(lora=opts, training=args, runtime={}), adapter=LORA)
        bound = LORA.bind(run, model, layout, torch.device("cpu"))
        self.assertEqual(bound.layer_count, 5)
        self.assertFalse(model.layers[0].proj.q.weight.requires_grad)
        self.assertFalse(model.shared_block_modulation.base.bias.requires_grad)
        self.assertEqual(model.shared_block_modulation.alpha, 4.)
        self.assertEqual(model.layers[1].proj.ffn_down.down.shape[0], 2)
        self.assertEqual(model.layers[1].proj.q.down.shape[0], 4)
        expected = LORA.parameter_count(opts, layout)
        self.assertEqual(expected, sum(p.numel() for p in bound.params.values()))
        self.assertEqual(expected, sum(group["trainable"] for group in layout.groups))
        opt = make_optimizer(bound.optimizer_groups, args)
        scales = {id(p): group["lr_scale"] for group in opt.param_groups for p in group["params"]}
        self.assertEqual(scales[id(model.layers[1].proj.v.down)], 0.25)
        self.assertEqual(scales[id(model.layers[1].proj.v.up)], 0.5)
        self.assertEqual(scales[id(model.layers[1].proj.ffn_up_gate.up)], 2.)
        self.assertEqual(scales[id(model.shared_block_modulation.down)], 1.)
        self.assertEqual(first_adapted(opts), 0)
        self.assertEqual(first_adapted({**opts, "mod_rank": 0}), 1)
        self.assertEqual(max_rank(opts), 4)

    def test_conflicts_invalid_types_layer_limits_and_unusual_shapes(self):
        bad = [{"rank": True}, {"rank": 3.2}, {"blocks": [1,1]}, {"unknown": 2},
               {"blocks":[42]}, {"blocks":[-1]}, {"blocks":[False]}, {"blocks": "3"},
               {"alpha": 0}, {"learning_rate": float("nan")}, {"learning_rate": -1},
               {"targets": "bad"}, {"targets": "custom", "projections":["q","q"]}]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(UserError):
                validate_groups({"groups": [item]})
        with self.assertRaisesRegex(UserError, "重复选择"):
            validate_groups({"groups":[{"targets":"attention"}, {"blocks":[1], "targets":"qv"}]})
        opts = dict(rank=4, alpha=8., groups=[dict(blocks=[2])])
        with self.assertRaisesRegex(UserError, "0 至 1"):
            resolve_layout(DIT, opts, 0.0001)
        opts["groups"] = [{"rank":33}]
        with self.assertRaisesRegex(UserError, "rank"):
            LORA.check_layout(opts, resolve_layout(DIT,opts,0.0001),None)
