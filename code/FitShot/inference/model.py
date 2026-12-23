"""Single-device engine for replay and the online HF benchmark."""
import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


def tokenizer(path, backend=None, trust=False, task=None):
    from tokenizers import Tokenizer

    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=trust
    )
    if task == "commit" and not backend and path.name.startswith("CodeLlama-"):
        # Rebuild the archived non-legacy Metaspace backend from the model vocabulary.
        d = json.loads((path / "tokenizer.json").read_text())
        d["normalizer"] = None
        d["pre_tokenizer"] = dict(
            type="Metaspace", replacement="▁", prepend_scheme="first", split=False
        )
        tok._tokenizer = Tokenizer.from_str(json.dumps(d))
        tok.backend_tokenizer.add_special_tokens(
            ["▁<PRE>", "▁<SUF>", "▁<MID>", "▁<EOT>", "<FILL_ME>"]
        )
    if backend:
        d = json.loads(backend.read_text())
        try:
            tok._tokenizer = Tokenizer.from_str(json.dumps(d))
        except Exception:
            if not isinstance(d["model"]["merges"][0], list) or d["model"].pop(
                "ignore_merges", False
            ):
                raise
            d["model"]["merges"] = [" ".join(x) for x in d["model"]["merges"]]
            tok._tokenizer = Tokenizer.from_str(json.dumps(d))
    if tok.is_fast:
        tok.backend_tokenizer.no_truncation()
        tok.backend_tokenizer.no_padding()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load(path, device, trust=False):
    config = AutoConfig.from_pretrained(
        path, local_files_only=True, trust_remote_code=trust
    )
    attention = "eager" if config.model_type in ["gpt_neo", "deepseek_v2"] else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=trust,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation=attention,
    )
    return Engine(model.to(device).eval())


class Engine:
    def __init__(self, model):
        self.model = model
        self.device = model.lm_head.weight.device
        self.backbone = model.model if hasattr(model, "model") else model.transformer
        self.head_weight = model.lm_head.weight.detach().float()
        self.head_bias = (
            model.lm_head.bias.detach().float()
            if model.lm_head.bias is not None
            else None
        )

    def head(self, hidden):
        # Score with FP32 head arithmetic. BF16 GEMMs of different row counts
        # round differently; this also makes selected-position CE stable.
        z = torch.nn.functional.linear(hidden.float(), self.head_weight, self.head_bias)
        cap = getattr(self.model.config, "final_logit_softcapping", None)
        if cap:
            z = z.div(cap).tanh().mul(cap)
        bias = getattr(self.model, "final_logits_bias", None)
        if bias is not None:
            z = z + bias
        return z

    def losses(self, ids, positions):
        if not positions or min(positions) < 1:
            raise ValueError("Invalid causal target positions")

        with torch.inference_mode():
            x = torch.tensor([ids], device=self.device)
            h = self.backbone(input_ids=x, use_cache=False).last_hidden_state
            result = []
            for start in range(0, len(positions), 32):
                ps = positions[start : start + 32]
                z = self.head(h[0, torch.tensor(ps, device=self.device) - 1])
                y = x[0, torch.tensor(ps, device=self.device)]
                result.extend(
                    torch.nn.functional.cross_entropy(z, y, reduction="none")
                    .double()
                    .cpu()
                    .tolist()
                )
        return result
