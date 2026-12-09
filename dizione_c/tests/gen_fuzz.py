"""More inputs for the gate, made by damaging the sentences of the corpus: characters dropped,
doubled, swapped or replaced by digits, signs, capitals, accents and marks, and pieces of two
sentences glued together. Deterministic (fixed seed).

    python gen_fuzz.py SENTENCES COUNT > fuzz.txt
"""
import random, sys

rnd = random.Random(424242)
texts = [t for t in open(sys.argv[1], encoding="utf-8").read().split("\n") if t]
count = int(sys.argv[2])
bits = list("0123456789") * 3 + list(".,;:!?-–—'\"()[]{}<>=+*/^%$£€¥#@&~_|\\ \t") * 2 + list("ABCXYZaeiouklrs") + list("éñüßøÆœ²³½¼°×÷≤≥≠≈π√∞…’“”‘«»😀→")
bits += [" a ", " A ", " I ", " k ", " vs. ", " Dr. ", " St. ", " no. ", " p.m. ", " USD ", " km ", " kg ", " ft ", " 1/2 ", " 3:45 ", " 2026 ", "www.", ".com", "@", "://",
         " = ", " > ", " < ", ">=", "!=", " x ", "'s", "'ll", "n't", "ing", "ed", "s ", "{", "}", "", "", "", "", "‍", "️", " ", "́"]


def damage(text):
    chars = list(text)
    for _ in range(rnd.randrange(1, 6)):
        k = rnd.randrange(8)
        at = rnd.randrange(len(chars) + 1)
        if k == 0 and chars: del chars[min(at, len(chars) - 1)]
        elif k == 1 and chars: chars.insert(at, chars[min(at, len(chars) - 1)] * rnd.randrange(1, 4))
        elif k == 2 and len(chars) > 1:
            a = min(at, len(chars) - 2)
            chars[a], chars[a + 1] = chars[a + 1], chars[a]
        elif k == 3 and chars:
            a = min(at, len(chars) - 1)
            chars[a] = chars[a].upper() if rnd.random() < .5 else chars[a].lower()
        elif k == 4:
            a, b = sorted((at, rnd.randrange(len(chars) + 1)))
            chars[a:b] = [c.upper() for c in chars[a:b]]
        else: chars.insert(at, rnd.choice(bits))
    return "".join(chars)


for _ in range(count):
    text = rnd.choice(texts)
    if rnd.random() < .25:
        other = rnd.choice(texts)
        text = text[:rnd.randrange(len(text) + 1)] + rnd.choice(["", " ", ". ", ", ", "-", "/"]) + other[rnd.randrange(len(other) + 1):]
    print(damage(text).replace("\n", " ").replace("\r", " "))
