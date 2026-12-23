"""Keep generation probabilities separate from FP32 replay scores."""
import math


def sampled(output):
    tables = output.logprobs or []
    result = []
    for i, token in enumerate(output.token_ids):
        entry = (tables[i] or {}).get(token) if i < len(tables) else None
        value = float(entry.logprob) if entry is not None else None
        result.append(
            value
            if value is not None and math.isfinite(value) and value <= 1e-4
            else None
        )
    return result


def finalize(row, tok):
    from ..selection.prefix_nll import body_positions

    for s in row["trials"]:
        ids = s["generated_token_ids"]
        lp = s["generated_token_logprobs"]
        if len(ids) != len(lp):
            raise ValueError("Token/probability length mismatch")
        s["body_positions"] = body_positions(tok, ids, len(ids))
        s["raw_with_special"] = tok.decode(ids, skip_special_tokens=False)
        s["empty_output"] = not s["prediction"]
        s["probability_status"] = (
            "not_generated" if not ids else ("missing" if None in lp else "complete")
        )
        end = s.get("prefix_end", len(ids))
        s["prefix_positions"] = body_positions(tok, ids[:end])
        s.setdefault(
            "segments",
            [
                dict(
                    start=0,
                    end=end,
                    reason="prefix" if end < len(ids) else s["finish_reason"],
                )
            ],
        )
        if end < len(ids) and s["segments"][-1]["end"] < len(ids):
            s["segments"].append(
                dict(start=end, end=len(ids), reason=s["finish_reason"])
            )
    return row
