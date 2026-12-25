"""Small local causal LM. No GPU, network or pretrained weights required."""
import importlib.util, json, sys, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tempfile import TemporaryDirectory
from fitshot.inference.logprobs import sampled, finalize
from fitshot.evaluation.metrics import compute
from fitshot.baselines.adaptive_k import adaptive
from fitshot.baselines.mbr import mbr
from fitshot.retrieval.cone import cone_order
from fitshot.evaluation.main_results.evaluate import evaluate


class MetricTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(mbr([""] * 5), 1)
        self.assertEqual(mbr(["", "one", "", "", ""]), 2)

    def test_metrics(self):
        results = compute(
            ["alpha beta gamma delta", ""], ["alpha beta gamma delta", "abc"], "commit"
        )
        self.assertEqual(results["EM"].tolist(), [100, 0])
        self.assertAlmostEqual(results["CIDEr"][0], 10.0)
        self.assertAlmostEqual(results["BLEU"][1], 36.787944117)
        self.assertEqual(set(results), {"EM", "BLEU", "CIDEr"})

    def test_lookups(self):
        result = SimpleNamespace(
            token_ids=[1, 2],
            logprobs=[
                {0: SimpleNamespace(logprob=-0.1), 1: SimpleNamespace(logprob=-2)},
                {},
            ],
        )
        self.assertEqual(sampled(result), [-2, None])

    def test_ranking(self):
        scores = [10, 7, 6, 5, 4, 3]
        self.assertEqual(adaptive(scores), 1)
        self.assertEqual(cone_order([2, 1, 1, None, 3, 4]), [1, 2, 0, 4, 5])


@unittest.skipUnless(
    importlib.util.find_spec("transformers") and importlib.util.find_spec("torch"),
    "requires inference environment",
)
class PipelineTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from fitshot.inference.model import Engine
        from fitshot.inference.generation import Trial
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        torch.manual_seed(193)
        torch.set_num_threads(1)
        v = {
            "<unk>": 0,
            "<eos>": 1,
            "<pad>": 2,
            **{"word" + str(i): i + 3 for i in range(61)},
        }
        t = Tokenizer(models.WordLevel(v, unk_token="<unk>"))
        t.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tok = PreTrainedTokenizerFast(
            tokenizer_object=t, unk_token="<unk>", eos_token="<eos>", pad_token="<pad>"
        )
        self.tok.chat_template = "{% for msg in messages %}{{ msg['role'] + ' ' + msg['content'] + ' ' }}{% endfor %}"
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=4096,
                eos_token_id=1,
                bos_token_id=0,
                pad_token_id=2,
            )
        )
        self.e = Engine(model.eval())
        self.pool = [dict(code=f"word1 word{i}", nl="word3 word4") for i in range(6)]
        self.q = dict(idx=0, id="a", code="word1 word0", nl="word3")
        self.order = list(range(6))
        self.trial = Trial(self.e, self.tok, "comment", "tiny", (4096, 15))

    def test_continuation(self):
        import torch

        with torch.inference_mode():
            row = finalize(
                self.trial.run("FitShot", self.q, self.pool, dict(rank=self.order)),
                self.tok,
            )
            full = self.trial.run("MBR", self.q, self.pool, dict(rank=self.order))
        n = row["selected_n"] - 1
        win = row["trials"][n]
        self.assertEqual(
            win["generated_token_ids"], full["trials"][n]["generated_token_ids"]
        )
        self.assertEqual(len(win["segments"]), 2)
        self.assertTrue(row["shared_prefix"])
        for t in row["trials"]:
            self.assertEqual(
                len(t["generated_token_ids"]), len(t["generated_token_logprobs"])
            )
            self.assertEqual(len(t["prefix_positions"]), 8)

    def test_overflow(self):
        self.trial.limit = 1
        row = finalize(
            self.trial.run("FitShot", self.q, self.pool, dict(rank=self.order)),
            self.tok,
        )
        self.assertTrue(
            all(
                t["finish_reason"] == "context_overflow" and t["prefix_nll"] is None
                for t in row["trials"]
            )
        )

    def test_offline(self):
        from fitshot.inference.offline import generate, replay
        import torch

        def response(prompt_token_ids, sampling_params, use_tqdm):
            self.assertEqual(sampling_params.logprobs, 1)
            ids = prompt_token_ids[0]
            cap = sampling_params.max_tokens
            lp = SimpleNamespace(logprob=-1)
            o = SimpleNamespace(
                token_ids=[5] * cap,
                logprobs=[{5: lp}] * cap,
                text="word2 " * cap,
                finish_reason="length",
            )
            return [
                SimpleNamespace(
                    prompt_token_ids=ids,
                    prompt_logprobs=[{x: lp} for x in ids],
                    outputs=[o],
                )
            ]

        engine = SimpleNamespace(generate=response)
        for model, task in [
            ("tiny", "comment"),
            ("CodeLlama-7b-Instruct-hf", "comment"),
            ("CodeLlama-7b-Instruct-hf", "commit"),
            ("Yi-Coder-9B-Chat", "commit"),
        ]:
            self.tok.name_or_path = model
            with patch.dict(
                sys.modules, {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}
            ), torch.inference_mode():
                result = generate(
                    engine,
                    self.tok,
                    task,
                    self.q,
                    self.pool,
                    self.order,
                    (4096, 15),
                    "bm25",
                )
                result = finalize(result, self.tok)
                replay(self.e, self.tok, task, self.q, self.pool, result, (4096, 15))
            result.update(
                scores=[9, 8, 7, 6, 5, 4],
                run=dict(stage="generate"),
                score_run={"stage": "replay"},
                dataset=dict(task=task),
                ranking="bm25",
                reference="word2",
                score_backend=result["selector_protocol"],
                full_score_backend="hf-fp32-head",
            )
            if model.startswith("Yi"):
                self.assertEqual(len(result["trials"][0]["segments"]), 2)
            with TemporaryDirectory() as d:
                p = Path(d) / "scored.jsonl"
                p.write_text(json.dumps(result) + "\n")
                table = evaluate(p, sensitivity=True)
                self.assertEqual(len(table["sensitivity"]), 19)
                self.assertEqual(set(table["ablation"]), {"code_only", "prefix_only"})
                self.assertIn("Adaptive_k", table["methods"])
                result["ranking"] = "cone"
                p.write_text(json.dumps(result) + "\n")
                methods = evaluate(p)["methods"]
                self.assertEqual(methods["ConE"]["counts"], [0, 0, 0, 0, 1])
                self.assertEqual(set(methods), {"FitShot", "ConE", "Best_Fixed"})
