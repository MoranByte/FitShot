from functools import lru_cache


@lru_cache(maxsize=1)
def scorer(model):
    import torch
    from bert_score import BERTScorer

    torch.backends.cuda.matmul.allow_tf32 = False
    return BERTScorer(
        model_type=str(model),
        num_layers=17,
        batch_size=64,
        idf=False,
        lang="en",
        rescale_with_baseline=False,
        use_fast_tokenizer=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


def f1(pred, ref, model):
    return (
        scorer(model)
        .score([p.strip() for p in pred], [r.strip() for r in ref], batch_size=64)[2]
        .tolist()
    )
