import torch
from ..selection.prefix_nll import body_positions


def decode(self, s, partial=False, native=False):
    ids = s["generated_token_ids"]
    while not s["finish_reason"]:
        if ids:
            s["kv"], s["last"] = self.forward(ids[-1:], s["kv"])
        logits = self.e.model.lm_head(s["last"]).float()[0]
        y = logits.argmax().item()
        ids.append(y)
        s["generated_token_logprobs"].append(logits.log_softmax(0)[y].item())
        if native:
            s["prefix_losses"].append((torch.logsumexp(logits, 0) - logits[y]).item())
        elif partial:
            s["prefix_losses"].append(
                -self.e.head(s["last"])[0].log_softmax(0)[y].item()
            )
        raw = self.tok.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if y in self.eos:
            s["finish_reason"] = "eos"
        elif "</Repair>" in raw:
            s["finish_reason"] = "stop"
        elif len(ids) >= min(self.cap, self.limit - s["prompt_tokens"]):
            s["finish_reason"] = "length"
        if partial and len(body_positions(self.tok, ids)) >= 8:
            break
    if partial:
        pos = body_positions(self.tok, ids)
        s["prefix_nll"] = (
            sum(s["prefix_losses"][j] for j in pos) / len(pos) if pos else None
        )
        s["prefix_end"] = len(ids)
        if not s["finish_reason"]:
            s["finish_reason"] = "prefix"
    if ids:
        s["raw"] = raw
        s["prediction"] = raw.split("</Repair>", 1)[0].split("<Repair>", 1)[-1].strip()
    return s
