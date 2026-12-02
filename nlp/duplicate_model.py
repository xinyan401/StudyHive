"""
Hybrid duplicate-question classifier.

Pair features (lexical + character + semantic + structural)
-> HistGradientBoostingClassifier -> probability of "duplicate".
The decision threshold is tuned on held-out data to maximise F1.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_recall_curve


class DuplicateClassifier:

    def __init__(self, featurizer, seed=42):
        self.featurizer = featurizer
        self.clf = HistGradientBoostingClassifier(
            max_iter=1200, learning_rate=0.08, max_leaf_nodes=63,
            l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, random_state=seed,
        )
        self.threshold = 0.5

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def proba(self, X):
        return self.clf.predict_proba(X)[:, 1]

    def tune_threshold(self, X_dev, y_dev):
        p = self.proba(X_dev)
        prec, rec, thr = precision_recall_curve(y_dev, p)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        best = int(np.argmax(f1[:-1]))
        self.threshold = float(thr[best])
        return self.threshold, float(f1[best])

    def feature_importance(self, X, y, n_repeats=3, seed=42):
        """Permutation importance per feature group (drop in F1 when shuffled)."""
        rng = np.random.RandomState(seed)
        base = f1_score(y, self.proba(X) >= self.threshold)
        scores = {}
        for name, cols in self.featurizer.groups.items():
            drops = []
            for _ in range(n_repeats):
                Xp = X.copy()
                Xp[:, cols] = Xp[rng.permutation(len(Xp))][:, cols]
                drops.append(base - f1_score(y, self.proba(Xp) >= self.threshold))
            scores[name] = float(np.mean(drops))
        return scores
