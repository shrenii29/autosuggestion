"""Predictors used by the evaluation harness.

Interface (every predictor, including the future GPT one, must follow it):

    fit(train_sentences)            # train_sentences: list[list[str]] (words)
    predict(prefix_words) -> list[(word, prob)]   # best first, at least 10 items

`prob` must be a real probability of that word given the prefix (it is used as
the confidence for coverage/precision curves and calibration).
"""
from __future__ import annotations

from collections import Counter, defaultdict

BOS = "<s>"


class FreqPredictor:
    """Context-free baseline: always the most frequent training words."""
    name = "freq"

    def __init__(self, top: int = 10):
        self.top_n = top

    def fit(self, sents):
        c1 = Counter(w for s in sents for w in s)
        n, v = sum(c1.values()), len(c1)
        self.top = [(w, (c + 1) / (n + v + 1)) for w, c in c1.most_common(self.top_n)]

    def predict(self, prefix):
        return self.top


class NGramPredictor:
    """Word trigram, interpolated with Witten-Bell smoothing, add-one unigram.

    All probabilities are exact values of the smoothed model (not renormalized
    over a candidate set). Candidates = most frequent followers of the last two
    words, of the last word, plus the most frequent unigrams.
    """
    name = "ngram"

    def __init__(self, top: int = 10, n_ctx: int = 50, n_uni: int = 30):
        self.top_n, self.n_ctx, self.n_uni = top, n_ctx, n_uni
        self._cache = {}

    def fit(self, sents):
        self.c1 = Counter()
        self.c2 = defaultdict(Counter)
        self.c3 = defaultdict(Counter)
        for s in sents:
            w = [BOS, BOS] + list(s)
            for i in range(2, len(w)):
                self.c1[w[i]] += 1
                self.c2[w[i - 1]][w[i]] += 1
                self.c3[(w[i - 2], w[i - 1])][w[i]] += 1
        self.N = sum(self.c1.values())
        self.V = len(self.c1)
        self.n2 = {b: sum(c.values()) for b, c in self.c2.items()}
        self.n3 = {h: sum(c.values()) for h, c in self.c3.items()}
        self.top_uni = [w for w, _ in self.c1.most_common(self.n_uni)]
        self._cache = {}

    def p1(self, w):
        return (self.c1.get(w, 0) + 1) / (self.N + self.V + 1)

    def p2(self, w, b):
        c = self.c2.get(b)
        if not c:
            return self.p1(w)
        n, t = self.n2[b], len(c)
        return (c.get(w, 0) + t * self.p1(w)) / (n + t)

    def p3(self, w, a, b):
        c = self.c3.get((a, b))
        if not c:
            return self.p2(w, b)
        n, t = self.n3[(a, b)], len(c)
        return (c.get(w, 0) + t * self.p2(w, b)) / (n + t)

    def predict(self, prefix):
        a = prefix[-2] if len(prefix) >= 2 else BOS
        b = prefix[-1] if len(prefix) >= 1 else BOS
        key = (a, b)
        if key in self._cache:
            return self._cache[key]
        cands = set(self.top_uni)
        if (a, b) in self.c3:
            cands.update(w for w, _ in self.c3[(a, b)].most_common(self.n_ctx))
        if b in self.c2:
            cands.update(w for w, _ in self.c2[b].most_common(self.n_ctx))
        scored = sorted(((w, self.p3(w, a, b)) for w in cands), key=lambda x: -x[1])
        res = scored[: self.top_n]
        self._cache[key] = res
        return res


REGISTRY = {"freq": FreqPredictor, "ngram": NGramPredictor}


def make_predictor(name: str, **kw):
    """kw is only used by 'gpt': model, adapter, prepend, beam, max_depth,
    max_vocab, min_count, fp16, device."""
    if name == "gpt":
        from gpt_predictor import GPTPredictor, HFBackend      # lazy: needs torch
        if not kw.get("model"):
            raise SystemExit("predictor 'gpt' needs --model (hub id or local folder)")
        be = HFBackend(kw["model"], adapter=kw.get("adapter"), device=kw.get("device"),
                       fp16=kw.get("fp16", False), prepend=kw.get("prepend", ""))
        return GPTPredictor(be, beam=kw.get("beam", 24), max_depth=kw.get("max_depth", 5),
                            max_vocab=kw.get("max_vocab", 50000), min_count=kw.get("min_count", 2))
    if name not in REGISTRY:
        raise SystemExit(f"unknown predictor '{name}'. Available: {sorted(REGISTRY) + ['gpt']}")
    return REGISTRY[name]()