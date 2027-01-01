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
    def test_rank_table_respects_scope_manual_rank_and_learning_rate(self):
        opts = dict(rank=4, alpha=8., dropout=0., block_ranks=[3, 5],
                    block_lr=[dict(start=1, end=1, ratio=0.5)],
                    groups=[dict(targets="qv"), dict(blocks=[1], targets="ffn", rank=2, alpha=5.)])
        args = dict(learning_rate=0.0001, optimizer="adamw", weight_decay=0.)
        layout = resolve_layout(DIT, opts, args["learning_rate"])
        model = MossDiT(DIT)
        run = SimpleNamespace(cfg=dict(lora=opts, training=args, runtime={}), adapter=LORA)
        bound = LORA.bind(run, model, layout, torch.device("cpu"))
        self.assertEqual([block.proj.q.down.shape[0] for block in model.layers], [3, 5])
        self.assertEqual(model.layers[1].proj.ffn_down.down.shape[0], 2)
        self.assertEqual(model.layers[1].proj.ffn_down.alpha, 5.)
        self.assertFalse(model.layers[0].proj.ffn_down.weight.requires_grad)
        self.assertEqual(LORA.parameter_count(opts, layout), sum(p.numel() for p in bound.params.values()))
        self.assertEqual(sum(g["trainable"] for g in layout.groups), LORA.parameter_count(opts, layout))
        self.assertEqual([s[1] for s in layout.spans], [[0], [1], [1]])
        self.assertEqual([g["index"] for g in layout.groups], [1, 2, 3])
        self.assertEqual([g["group_index"] for g in layout.groups], [1, 1, 2])
        self.assertEqual(max_rank(opts, DIT["num_layers"]), 5)
        exported = LORA.projection_export(opts, layout)
        for name, info in exported.shapes.items():
            self.assertEqual(info["lora_down.weight"][0], layout.overrides[name]["rank"])
            self.assertEqual(exported.alpha_for(name), layout.overrides[name]["alpha"])
        opt = make_optimizer(bound.optimizer_groups, args)
        scales = {id(p): group["lr_scale"] for group in opt.param_groups for p in group["params"]}
        self.assertEqual(scales[id(model.layers[1].proj.q.down)], 0.5)
        self.assertEqual(scales[id(model.layers[0].proj.q.down)], 1.)

    def test_cache_uses_only_ranks_of_trained_projections(self):
        from lp_trainer.components.moss_image.memory import projection_factor

        opts = dict(rank=128, blocks=[1], block_ranks=[256, 16])
        cfg = dict(components={"adapter": "lora"}, lora=opts)
        self.assertEqual(max_rank(opts, 2), 16)
        self.assertEqual(projection_factor(cfg, DIT), 1)
        opts["block_ranks"][1] = 0
        self.assertEqual(max_rank(opts, 2), 128)
        self.assertEqual(projection_factor(cfg, DIT), 0)
        self.assertEqual(max_rank(dict(rank=32, block_ranks=[16]), 2), 32)
        self.assertEqual(max_rank(dict(rank=32, block_ranks=[16, 16]), 2), 16)
        self.assertEqual(max_rank(dict(rank=32, groups=[dict(rank=8)], block_ranks=[256]), 2), 8)

    def test_rank_table_dimension_and_inheritance(self):
        opts = dict(rank=4, alpha=8., targets="qv", block_ranks=[2])
        layout = resolve_layout(DIT, opts, 0.0001)
        self.assertEqual([g["rank"] for g in layout.groups], [2, 4])
        self.assertEqual(list(layout), list(resolve_layout(DIT, {**opts, "block_ranks": []}, 0.0001)))
        self.assertEqual([g["rank"] for g in resolve_layout(DIT, {**opts, "block_ranks": [0, 2]}, 0.).groups], [4, 2])
        for value in ([-1], [True], [1, 2, 0], [3.5], [257], ["3"], {}):
            with self.subTest(value=value), self.assertRaisesRegex(UserError, "block_ranks"):
                resolve_layout(DIT, {**opts, "block_ranks": value}, 0.0001)
        with self.assertRaisesRegex(UserError, "rank"):
            LORA.check_layout(opts, resolve_layout(DIT, {**opts, "block_ranks": [33]}, 0.0001), None)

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
