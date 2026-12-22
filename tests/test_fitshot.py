import importlib.util
import unittest
from types import SimpleNamespace
from fitshot import select
from fitshot.stage1.prompts import messages
from fitshot.stage1.retrieval import Retriever
from fitshot.stage2.scoring import body_positions, score


class Characters:
    all_special_ids = []

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def __call__(self, text, **kwargs):
        return dict(
            input_ids=list(map(ord, text)),
            offset_mapping=[(i, i + 1) for i in range(len(text))],
        )


class Tests(unittest.TestCase):
    def test_fusion(self):
        self.assertEqual(select([[1, 2]], [[4, 0]]).item(), 2)

    def test_tie(self):
        self.assertEqual(select([[1 + 1e-13, 1]], [[1, 1]]).item(), 1)

    def test_missing(self):
        self.assertEqual(
            select([[1, 2], [2, 1]], [[None, 2], [None, None]]).tolist(), [2, 2]
        )
        with self.assertRaises(ValueError):
            select([[None, None]], [[1, 1]])

    def test_retrieval_and_prompts(self):
        pool = [dict(code=word, nl="demo") for word in ("one", "two", "three")]
        demos = Retriever(pool).retrieve("two", 1)
        self.assertEqual(demos, [pool[1]])
        for task, marker in [("comment", "###Code:"), ("commit", "###Diff:")]:
            chat = messages(task, "query", demos)
            self.assertTrue(chat[-1]["content"].startswith(marker))
            self.assertEqual(chat[-2]["content"], "<Repair>demo</Repair>")

    def test_mask(self):
        for end in ("</Repair>", "</Rep"):
            ids = list(map(ord, "<Repair> a b" + end))
            self.assertEqual(body_positions(Characters(), ids), [9, 11])
        self.assertEqual(
            len(body_positions(Characters(), list(map(ord, "abcdefghij")))), 8
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_causal_alignment(self):
        import torch

        head = torch.nn.Linear(128, 128, bias=False)
        head.weight.data.copy_(torch.eye(128))

        def backbone(input_ids, use_cache):
            h = torch.nn.functional.one_hot(input_ids, 128).float()
            return SimpleNamespace(last_hidden_state=h)

        model = SimpleNamespace(
            training=False,
            model=backbone,
            config=SimpleNamespace(),
            get_output_embeddings=lambda: head,
        )
        result = score(
            model, Characters(), "###Diff:\naa<Repair>", "aa", "commit", [62, 97]
        )
        self.assertAlmostEqual(
            result["prefix_token_nll"][1] - result["prefix_token_nll"][0], 1, places=5
        )
        self.assertAlmostEqual(result["code_nll"], result["prefix_nll"])


if __name__ == "__main__":
    unittest.main()
