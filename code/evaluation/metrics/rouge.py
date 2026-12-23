"""Single-reference COCO ROUGE-L with beta=1.2."""


def rouge_l(pred, ref):
    x, y = pred.split(), ref.split()
    row = [0] * (len(y) + 1)
    for a in x:
        prev = row
        row = [0]
        for j, b in enumerate(y):
            row.append(prev[j] + 1 if a == b else max(prev[j + 1], row[-1]))
    if not row[-1]:
        return 0.0
    p, r = row[-1] / len(x), row[-1] / len(y)
    return (1 + 1.2**2) * p * r / (r + 1.2**2 * p)
