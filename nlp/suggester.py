"""
Next-word suggestions while a student types.

An improved version of the A1 question-pattern language model.
A1 showed that Laplace smoothing over-smooths sparse trigram
counts (trigram perplexity 1,559.85 vs bigram 361.65), so here
suggestions are ranked with Stupid Backoff: use the trigram when
the context has been seen, otherwise back off to the bigram and
then the unigram, with a 0.4 penalty per back-off step.
"""

from collections import Counter, defaultdict

from .text import tokens

PUNCT = {"?", ".", "!", ",", ";"}
BACKOFF = 0.4


class NGramSuggester:

    def __init__(self, min_count=2):
        self.min_count = min_count
        self.uni = Counter()
        self.bi = defaultdict(Counter)
        self.tri = defaultdict(Counter)
        self.total = 0

    def fit(self, questions):
        for q in questions:
            t = ["<s>", "<s>"] + tokens(q)
            for i in range(2, len(t)):
                w = t[i]
                self.uni[w] += 1
                self.bi[t[i - 1]][w] += 1
                self.tri[(t[i - 2], t[i - 1])][w] += 1
        # prune rare entries to keep the model small
        self.tri = {k: Counter({w: c for w, c in v.items() if c >= self.min_count})
                    for k, v in self.tri.items()}
        self.tri = {k: v for k, v in self.tri.items() if v}
        self.bi = {k: Counter({w: c for w, c in v.items() if c >= self.min_count})
                   for k, v in self.bi.items()}
        self.bi = {k: v for k, v in self.bi.items() if v}
        self.total = sum(self.uni.values())
        return self

    def _scores(self, history, prefix=""):
        h = ["<s>", "<s>"] + history
        ctx2, ctx1 = (h[-2], h[-1]), h[-1]
        ok = lambda w: w.startswith(prefix) and w != prefix if prefix else True
        scores = {}
        tri = self.tri.get(ctx2)
        if tri:
            n = sum(tri.values())
            for w, c in tri.items():
                if ok(w):
                    scores[w] = c / n
        bi = self.bi.get(ctx1)
        if bi:
            n = sum(bi.values())
            for w, c in bi.most_common():
                if ok(w):
                    scores.setdefault(w, BACKOFF * c / n)
                    if len(scores) >= 60:
                        break
        if len(scores) < 10:
            added = 0
            for w, c in self.uni.most_common():
                if ok(w) and w not in scores and (not prefix or c >= 20):
                    scores[w] = BACKOFF * BACKOFF * c / self.total
                    added += 1
                    if added >= 30:
                        break
        return scores

    def suggest(self, text, k=5):
        """Top-k next words for a partial question."""
        history = tokens(text)
        prefix = ""
        if text and not text.endswith(" ") and history and history[-1] not in PUNCT:
            # user is in the middle of a word: complete it
            prefix = history[-1]
            history = history[:-1]
        cands = self._scores(history, prefix)
        ranked = sorted(((w, s) for w, s in cands.items() if w not in PUNCT),
                        key=lambda x: -x[1])
        return {"prefix": prefix,
                "words": [{"word": w, "score": round(s, 4)} for w, s in ranked[:k]]}

    def complete(self, text, max_words=4):
        """Greedy ghost-text completion of the current question."""
        history = tokens(text)
        out = []
        for _ in range(max_words):
            sc = self._scores(history + out)
            if not sc:
                break
            word_scores = {w: s for w, s in sc.items() if w not in PUNCT}
            punct_best = max((s for w, s in sc.items() if w in PUNCT), default=0)
            if not word_scores:
                break
            w = max(word_scores, key=word_scores.get)
            if punct_best > 2 * word_scores[w]:
                break            # the question is most likely finished here
            out.append(w)
        return " ".join(out)
