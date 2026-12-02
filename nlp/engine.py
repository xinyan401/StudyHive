"""
StudyHive engine: duplicate alerts, related questions and
typing suggestions over the live set of forum questions.

Two stages, as in production search systems:
1. Retrieval  - fast hybrid cosine (semantic + word + character)
               over every forum question -> top candidates.
2. Re-ranking - the trained hybrid classifier scores each
               candidate pair and gives a duplicate probability.
"""

import os
import pickle

import numpy as np
import scipy.sparse as sp


def _stack(a, b):
    if a is None:
        return b
    if sp.issparse(a):
        return sp.vstack([a, b]).tocsr()
    return np.vstack([a, b])


class ForumEngine:

    def __init__(self, bundle, config):
        self.cfg = config
        self.encoders = bundle["encoders"]
        self.templates = bundle["templates"]
        self.featurizer = bundle["featurizer"]
        self.model = bundle["model"]
        self.suggester = bundle["suggester"]
        self.meta = bundle.get("meta", {})
        self.ids = []
        self.texts = []
        self.vecs = {"word": None, "char": None, "lsa": None, "sbert": None}

    # ---------------- loading ----------------
    @classmethod
    def load(cls, config):
        path = os.path.join(config.MODEL_DIR, "studyhive_model.pkl")
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        engine = cls(bundle, config)
        # If the model was trained with SBERT but it is not installed now,
        # the classifier cannot run - tell the user clearly.
        if engine.meta.get("semantic") == "Sentence-BERT" and not engine.encoders.use_sbert:
            raise RuntimeError(
                "This model was trained with Sentence-BERT, but the "
                "sentence-transformers package is not installed. "
                "Install it (pip install sentence-transformers) or retrain "
                "with USE_SBERT = False in config.py.")
        return engine

    # ---------------- index ----------------
    def index(self, rows):
        """rows: list of (id, title)."""
        if not rows:
            return
        ids, texts = zip(*rows)
        enc = self.encoders.encode(list(texts))
        for k in self.vecs:
            if enc[k] is not None:
                self.vecs[k] = _stack(self.vecs[k], enc[k])
        self.ids.extend(ids)
        self.texts.extend(texts)

    def add(self, qid, title):
        self.index([(qid, title)])

    def size(self):
        return len(self.ids)

    # ---------------- search ----------------
    def _retrieve(self, enc, k):
        sem_key = "sbert" if self.vecs["sbert"] is not None else "lsa"
        sem = (self.vecs[sem_key] @ enc[sem_key].T).ravel()
        word = np.asarray((self.vecs["word"] @ enc["word"].T).todense()).ravel()
        char = np.asarray((self.vecs["char"] @ enc["char"].T).todense()).ravel()
        score = 0.5 * sem + 0.3 * word + 0.2 * char
        k = min(k, len(score))
        top = np.argpartition(-score, k - 1)[:k]
        return top[np.argsort(-score[top])], score

    def check(self, text, exclude_id=None, k=None):
        """
        Score a (new) question against the forum.
        Returns candidates sorted by duplicate probability.
        """
        text = (text or "").strip()
        if len(text.split()) < 3 or not self.ids or not self.templates.core(text):
            return []          # no topic words yet: nothing meaningful to compare
        k = k or self.cfg.CANDIDATES
        enc = self.encoders.encode([text])
        top, retrieval = self._retrieve(enc, k + 1)
        top = [i for i in top if self.ids[i] != exclude_id][:k]
        if not top:
            return []

        cand_texts = [self.texts[i] for i in top]
        n = len(top)
        enc_q = {key: (None if v is None else
                       (sp.vstack([v] * n).tocsr() if sp.issparse(v) else np.repeat(v, n, axis=0)))
                 for key, v in enc.items()}
        enc_c = {key: (None if self.vecs[key] is None else self.vecs[key][top]) for key in self.vecs}
        X = self.featurizer.transform([text] * n, cand_texts, enc_q, enc_c)
        prob = self.model.proba(X)

        names = self.featurizer.names
        results = []
        for j, i in enumerate(top):
            f = dict(zip(names, X[j]))
            sem = f.get("sbert_cos", f["lsa_cos"])
            p = float(prob[j])
            explain = self.featurizer.explain(text, self.texts[i])
            core_new = set(self.templates.core(text))
            covered = core_new & (set(explain["shared"]) | set(self.templates.core(self.texts[i])))
            coverage = len(covered) / max(len(core_new), 1)
            shares_topic = coverage >= 0.6
            alert = getattr(self.cfg, "ALERT_THRESHOLD", self.model.threshold)
            if p >= alert and (shares_topic or sem >= 0.8):
                level = "duplicate"
            elif p >= self.model.threshold:
                level = "similar"
            else:
                level = "related"
            results.append({
                "id": self.ids[i],
                "title": self.texts[i],
                "probability": round(p, 4),
                "level": level,
                "retrieval": round(float(retrieval[i]), 4),
                "coverage": round(coverage, 2),
                "signals": {
                    "meaning": round(float(sem), 3),
                    "wording": round(float(f["word_tfidf_cos"]), 3),
                    "spelling": round(float(f["char_tfidf_cos"]), 3),
                    "topic": round(float(f["core_tfidf_cos"]), 3),
                },
                "explain": explain,
            })
        results.sort(key=lambda r: -r["probability"])
        return results

    def related(self, qid, title, k=None):
        k = k or self.cfg.RELATED_SHOWN
        return self.check(title, exclude_id=qid)[:k]

    # ---------------- typing help ----------------
    def suggest(self, text, k=5):
        out = self.suggester.suggest(text, k)
        out["completion"] = self.suggester.complete(text) if text.endswith(" ") else ""
        tpl, core = self.templates.split(text)
        out["template"] = tpl
        return out
