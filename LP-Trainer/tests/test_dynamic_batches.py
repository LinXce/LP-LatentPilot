"""One schedule for preflight, shuffling, partial epochs and the post-encoding worker."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from lp_trainer.config import load
from lp_trainer.files import UserError
from lp_trainer.models.token_plan import Unsupported, counter
from lp_trainer.plan import epoch_batches, exposure, training_plan
from lp_trainer.validation import preflight
from tests.fixtures import tiny_pipeline


def row(text, repeats=1):
    return dict(bucket=[64, 64], repeats=repeats, budget_text=text, image_tokens=16)


class DynamicPlanTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(batch_size=5, max_batch_tokens=90, token_bucketing=True, drop_last=False,
                         gradient_accumulation_steps=2, max_epochs=0, warmup_steps=0, max_steps=7,
                         dynamic_batch_size=True, seed=12)
        self.rows = [row(1, 5), row(6, 4), row(22, 3), row(34, 1), row(66, 2)]

    def test_budget_padding_tail_shuffle_and_partial_epoch(self):
        plan = training_plan(self.args, self.rows)
        self.assertEqual((plan.examples, plan.batches, plan.peak_tokens), (15, 7, 88))
        self.assertEqual((plan.batch_min, plan.batch_max, plan.total_epochs), (1, 5, 2))
        count = 0
        for epoch in range(plan.total_epochs):
            batches = epoch_batches(self.rows, 5, 12, epoch, settings=self.args)
            self.assertEqual(len(batches), plan.batches)
            self.assertEqual(batches, epoch_batches(self.rows, 5, 12, epoch, settings=self.args))
            self.assertEqual(Counter(i for b in batches for i in b), Counter({0:5,1:4,2:3,3:1,4:2}))
            for group in batches:
                need = (16 + max(self.rows[i]["budget_text"] for i in group)) * len(group)
                self.assertLessEqual(need, self.args["max_batch_tokens"])
            take = (plan.total_steps - epoch*plan.steps_per_epoch)*2
            count += sum(map(len,batches[:take]))
        self.assertEqual(count, exposure(self.args,self.rows,plan))

    def test_drop_last_and_explicit_limit_failures(self):
        args = {**self.args, "drop_last":True}
        plan = training_plan(args, self.rows)
        self.assertEqual((plan.examples,plan.dropped), (14,1))
        batches = epoch_batches(self.rows,5,12,0,settings=args)
        self.assertEqual(sum(map(len,batches)),14)
        with self.assertRaisesRegex(UserError,"drop_last"):
            training_plan(args,[row(1)])
        with self.assertRaisesRegex(UserError,"固定微批"):
            training_plan({**args,"dynamic_batch_size":False,"drop_last":False},self.rows)
        with self.assertRaisesRegex(UserError,"单张"):
            training_plan(args,[row(75)])
        with self.assertRaisesRegex(UserError,"本地分词器"):
            training_plan(args,[{"bucket":[64,64],"repeats":1}])

    def test_length_bands_and_legacy_epoch_order(self):
        rows = [row(1),row(64),row(65),row(67)]
        args = dict(self.args,max_batch_tokens=0,dynamic_batch_size=False)
        batches = list(epoch_batches(rows,5,12,0,settings=args))
        self.assertEqual({tuple(sorted(g)) for g in batches},{(0,1),(2,3)})
        self.assertEqual(epoch_batches(rows,5,12,0),epoch_batches(
            rows,5,12,0,settings=dict(args,token_bucketing=False)))


class LocalTokensTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = tiny_pipeline(Path(tmp.name))

    def test_cap_includes_empty_prompt_and_never_executes_arbitrary_templates(self):
        cfg = load(self.path)
        cfg["training"].update(dynamic_batch_size=True,max_batch_tokens=34,batch_size=4)
        checked = preflight(cfg)
        self.assertEqual(checked.token_stats["maximum"],5)
        self.assertEqual(checked.plan.peak_tokens,34)
        self.assertEqual(checked.estimates["microbatch_token_rows"],34)
        self.assertEqual(checked.plan.batch_counts,[{"size":1,"batches":1},{"size":2,"batches":1}])
        cfg["data"]["caption_dropout"] = 0.1
        with self.assertRaisesRegex(UserError,"空提示"):
            preflight(cfg)
        cfg["data"].update(max_tokens=3,caption_dropout=0.)
        with self.assertRaisesRegex(UserError,"max_tokens=3"):
            preflight(cfg)
        folder = self.path.parent/"model/tokenizer"
        path = folder/"chat_template.jinja"
        with patch.object(Path,"read_text",autospec=True,side_effect=lambda p,**kw:
                          "{{ raise_exception('side effect') }}" if p == path else p.read_bytes().decode()):
            with self.assertRaises(Unsupported):
                counter({"files":[{"path":str(f)} for f in folder.iterdir()]})
