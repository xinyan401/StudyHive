"""
Pair features for duplicate detection.

Each question pair becomes a vector of interpretable signals.
A gradient-boosted classifier learns how to combine them.
"""

import difflib

import numpy as np

from .text import (clean, content_words, intent, numbers,
                   proper_terms, has_negation, words)


def rowwise_cos(a, b):
    """Cosine of aligned rows (vectors are already L2-normalised)."""
    if hasattr(a, "multiply"):
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return np.einsum("ij,ij->i", a, b)


def jaccard(x, y):
    x, y = set(x), set(y)
    if not x and not y:
        return 1.0
    return len(x & y) / len(x | y)


INTERACTION_DIMS = 64      # LSA dimensions used for vector interaction features


class PairFeaturizer:

    def __init__(self, encoders, templates):
        self.enc = encoders
        self.tpl = templates
        self.k = min(INTERACTION_DIMS, encoders.lsa_components)
        vocab = encoders.word.vocabulary_
        idf = encoders.word.idf_
        self.idf = {w: idf[i] for w, i in vocab.items() if " " not in w}
        self.default_idf = float(np.max(idf))

    @property
    def names(self):
        n = ["word_tfidf_cos", "char_tfidf_cos", "lsa_cos"]
        if self.enc.use_sbert:
            n.append("sbert_cos")
        n += ["core_tfidf_cos", "content_jaccard", "core_jaccard",
              "idf_weighted_overlap", "unshared_content_words", "length_ratio",
              "length_diff", "same_intent", "same_first_word", "same_template",
              "number_mismatch", "proper_noun_jaccard", "proper_noun_mismatch",
              "negation_mismatch", "fuzzy_ratio"]
        n += [f"lsa_prod_{i}" for i in range(self.k)]
        n += [f"lsa_absdiff_{i}" for i in range(self.k)]
        return n

    @property
    def groups(self):
        """Feature groups for importance reporting (vector features grouped)."""
        g = {}
        for i, name in enumerate(self.names):
            key = "lsa_interaction" if name.startswith(("lsa_prod_", "lsa_absdiff_")) else name
            g.setdefault(key, []).append(i)
        return g

    def _idf_overlap(self, a, b):
        sa, sb = set(a), set(b)
        union = sa | sb
        if not union:
            return 1.0
        w = lambda t: self.idf.get(t, self.default_idf)
        return sum(w(t) for t in sa & sb) / sum(w(t) for t in union)

    def transform(self, q1, q2, enc1=None, enc2=None):
        q1 = list(q1)
        q2 = list(q2)
        big = len(q1) > 5000
        if big:
            print(f"    encoding {len(q1):,} question pairs...", flush=True)
        e1 = enc1 or self.enc.encode(q1, show_progress=big)
        e2 = enc2 or self.enc.encode(q2, show_progress=big)
        if big:
            print("    computing pair features...", flush=True)

        cols = [
            rowwise_cos(e1["word"], e2["word"]),
            rowwise_cos(e1["char"], e2["char"]),
            rowwise_cos(e1["lsa"], e2["lsa"]),
        ]
        if self.enc.use_sbert:
            cols.append(rowwise_cos(e1["sbert"], e2["sbert"]))

        core1 = [" ".join(self.tpl.core(q)) for q in q1]
        core2 = [" ".join(self.tpl.core(q)) for q in q2]
        cols.append(rowwise_cos(self.enc.word_vec(core1), self.enc.word_vec(core2)))

        rest = []
        total = len(q1)
        for i, (a, b, ca, cb) in enumerate(zip(q1, q2, core1, core2), 1):
            if big and i % 25000 == 0:
                print(f"      {i:,} / {total:,} pairs", flush=True)
            wa, wb = content_words(a), content_words(b)
            la, lb = len(words(a)), len(words(b))
            ta, _ = self.tpl.split(a)
            tb, _ = self.tpl.split(b)
            na, nb = numbers(a), numbers(b)
            pa, pb = proper_terms(a), proper_terms(b)
            rest.append([
                jaccard(wa, wb),
                jaccard(ca.split(), cb.split()),
                self._idf_overlap(wa, wb),
                len(set(wa) ^ set(wb)),
                min(la, lb) / max(la, lb, 1),
                abs(la - lb),
                float(intent(a) == intent(b)),
                float(bool(words(a)) and bool(words(b)) and words(a)[0] == words(b)[0]),
                float(bool(ta) and ta == tb),
                float(na != nb),
                jaccard(pa, pb) if (pa or pb) else 1.0,
                float(len(pa ^ pb) > 0),
                float(has_negation(a) != has_negation(b)),
                difflib.SequenceMatcher(None, clean(a), clean(b)).ratio(),
            ])

        a, b = e1["lsa"][:, :self.k], e2["lsa"][:, :self.k]
        X = np.column_stack(cols + [np.array(rest, dtype=float), a * b, np.abs(a - b)])
        return X.astype(np.float32)

    # -------- human-readable explanation for one pair --------
    def explain(self, a, b):
        wa, wb = content_words(a), content_words(b)
        ta, core_a = self.tpl.split(a)
        tb, core_b = self.tpl.split(b)
        sa, sb = set(wa), set(wb)
        return {
            "shared": sorted(sa & sb, key=lambda t: -self.idf.get(t, self.default_idf)),
            "only_new": sorted(sa - sb, key=lambda t: -self.idf.get(t, self.default_idf)),
            "only_existing": sorted(sb - sa, key=lambda t: -self.idf.get(t, self.default_idf)),
            "template_new": ta,
            "template_existing": tb,
            "intent_new": intent(a),
            "intent_existing": intent(b),
            "number_mismatch": numbers(a) != numbers(b),
            "proper_mismatch": sorted(proper_terms(a) ^ proper_terms(b)),
            "negation_mismatch": has_negation(a) != has_negation(b),
        }
