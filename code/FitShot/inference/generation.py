"""Single-request benchmark with shared prefill and continuation."""
import torch, json, hashlib, math
from ..selection.code_nll import query_mask
from ..prompts import render, messages
from ..retrieval.cone import cone_order
from ..baselines.mbr import utilities as mbr_utilities
from .prefix_generation import decode
from .continuation import continue_winner


def common(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def prepare(tok, t, q, pool, rank):
    text = render(tok, messages(t, q["code"], [pool[i] for i in rank]))
    ids, pos = query_mask(tok, text, q["code"], t)
    return ids, pos, rank


def digest(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


class Trial:
    def __init__(self, engine, tok, t, m, limits):
        self.e = engine
        self.tok = tok
        self.t = t
        self.limit, self.cap = limits
        eos = engine.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.ds = engine.model.config.model_type == "deepseek_v2"

    def forward(self, ids, kv=None):
        past = kv[0][0].shape[-2] if kv is not None else 0
        kw = {}
        if self.ds and len(ids) == 1:
            kw["attention_mask"] = torch.ones(
                (1, past + 1), device=self.e.device, dtype=torch.long
            )
        z = self.e.backbone(
            input_ids=torch.tensor([ids], device=self.e.device),
            past_key_values=kv,
            use_cache=True,
            **kw
        )
        cache = z.past_key_values
        if hasattr(cache, "to_legacy_cache"):
            cache = cache.to_legacy_cache()
        if cache[0][0].shape[-2] != past + len(ids):
            raise ValueError("Incompatible KV cache")
        return cache, z.last_hidden_state[0]

    def start(self, plan, base, scored):
        ids, ps, rank = plan
        s = dict(
            n=len(rank),
            demo_indices=rank,
            prompt_tokens=len(ids),
            prompt_sha256=digest(ids),
            reused_tokens=0,
            generated_token_ids=[],
            generated_token_logprobs=[],
            prefix_losses=[],
            code_nll=None,
            prefix_nll=None,
            finish_reason=None,
            raw="",
            prediction="",
        )
        if len(ids) >= self.limit:
            s["finish_reason"] = "context_overflow"
            return s
        k, kv = base
        if k >= min(ps):
            raise ValueError("Shared prefix overlaps scored query")
        cache, h = self.forward(ids[k:], kv)
        s.update(kv=cache, last=h[-1:].clone(), reused_tokens=k)
        if scored:
            losses = []
            for offset in range(0, len(ps), 64):
                part = ps[offset : offset + 64]
                y = torch.tensor([ids[j] for j in part], device=self.e.device)
                z = self.e.head(h[torch.tensor(part, device=self.e.device) - 1 - k])
                losses.extend(
                    torch.nn.functional.cross_entropy(z, y, reduction="none").tolist()
                )
            s["code_nll"] = sum(losses) / len(losses)
        return s

    decode = decode

    def run(self, method, q, pool, item):
        order = item["rank"]
        extra = {}
        base = (0, None)
        cone_tokens = 0
        if method == "ConE":
            scores = []
            for j in order:
                ids, ps, _ = prepare(self.tok, self.t, q, pool, [j])
                if len(ids) >= self.limit:
                    scores.append(None)
                    continue
                cone_tokens += len(ids)
                scores.append(sum(self.e.losses(ids, ps)))
            order = [order[j] for j in cone_order(scores)]
            extra.update(
                cone_nll=scores,
                cone_pool=len(scores),
                cone_strategy="single_round",
                scoreable=sum(v is not None for v in scores),
            )
            ns = [5]
        elif method == "Random":
            ns = [item["random_n"]]
        elif method == "Adaptive-k":
            v = item["scores"]
            ns = [max(range(1, 6), key=lambda i: v[i - 1] - v[i])]
        else:
            ns = range(1, 6)
        plans = [prepare(self.tok, self.t, q, pool, order[:n]) for n in ns]
        if len(plans) > 1:
            k = min(common(plans[0][0], p[0]) for p in plans[1:])
            k = min(k, min(min(p[1]) - 1 for p in plans))
            if k and k < self.limit:
                base = (k, self.forward(plans[0][0][:k])[0])
        trials = []
        for plan in plans:
            s = self.start(plan, base, method == "FitShot")
            self.decode(s, method == "FitShot")
            if method != "FitShot":
                s.pop("kv", None)
                s.pop("last", None)
            trials.append(s)
        if method == "FitShot":
            costs = [
                0.6 * s["code_nll"] + 0.4 * s["prefix_nll"]
                if s["prefix_nll"] is not None
                else math.inf
                for s in trials
            ]
            if min(costs) == math.inf:
                costs = [
                    s["code_nll"] if s["code_nll"] is not None else math.inf
                    for s in trials
                ]
            if not any(map(math.isfinite,costs)):
                extra["selection_error"]="no_scoreable_prompt"
            pick = next(i for i, c in enumerate(costs) if c <= min(costs) + 1e-12)
            win = trials[pick]
            continue_winner(self, win)
        elif method == "MBR":
            texts = [s["prediction"] for s in trials]
            utilities = mbr_utilities(texts)
            pick = max(range(5), key=utilities.__getitem__)
            extra["utilities"] = utilities
        else:
            pick = 0
        for s in trials:
            s.pop("kv", None)
            s.pop("last", None)
        win = trials[pick]
        return dict(
            idx=q["idx"],
            sample_id=q["id"],
            method=method,
            selected_n=None if "selection_error" in extra else win["n"],
            prediction=win["prediction"],
            decoded_tokens=sum(len(s["generated_token_ids"]) for s in trials),
            prompt_tokens_total=cone_tokens + sum(s["prompt_tokens"] for s in trials),
            prefill_tokens_actual=cone_tokens
            + base[0]
            + sum(
                s["prompt_tokens"] - s["reused_tokens"]
                for s in trials
                if s["finish_reason"] != "context_overflow"
            ),
            shared_prefix=base[0],
            trials=trials,
            **extra
        )
