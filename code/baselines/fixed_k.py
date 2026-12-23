def best_fixed(bleu):
    return int(bleu.mean(axis=0).argmax() + 1)
