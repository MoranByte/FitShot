"""Single-reference B-Norm, following ICSE 2023 artifact 7578503 (Zenodo)."""
from collections import Counter
import math, re, sys
from xml.sax.saxutils import unescape


def tokens(text):
    s = " ".join(re.findall(r"\w+|[^\s\w]", text.strip().lower()))
    s = unescape(s.replace("<skipped>", ""), {"&quot;": '"'})
    s = re.sub(
        r"([\x7b-\x7e\x5b-\x60\x20-\x26\x28-\x2b\x3a-\x40/])", r" \1 ", " " + s + " "
    )
    s = re.sub(r"([^0-9])([.,])", r"\1 \2 ", s)
    s = re.sub(r"([.,])([^0-9])", r" \1 \2", s)
    return re.sub(r"([0-9])(-)", r"\1 \2 ", s).split()


def sentence_bleu(prediction, reference):
    p, r = tokens(prediction), tokens(reference)
    total = 0.0
    for n in range(1, 5):

        def counts(words):
            return Counter(zip(*(words[i:] for i in range(n))))

        c = counts(p)
        smooth = int(n > 1)
        total += math.log(
            sum((c & counts(r)).values()) + smooth + sys.float_info.min
        ) - math.log(sum(c.values()) + smooth + sys.float_info.min)
    return math.exp(total / 4 + min(0, 1 - (len(r) + 1) / (len(p) + 1)))
