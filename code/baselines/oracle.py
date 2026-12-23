def oracle(bleu):
    return bleu.argmax(axis=1) + 1
