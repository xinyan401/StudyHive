"""
Evaluation charts for the dashboard and the group report.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
MAIN = "#257de0"        # StudyHive hybrid
ACCENT = "#f47230"
GREEN = "#00b894"
BASE = ["#9aa4b1", "#7b8594", "#b9c0ca", "#5f6b7a", "#c9a227"]
HYBRID = "StudyHive hybrid (gradient boosting)"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
})


def _save(fig, folder, name):
    fig.savefig(os.path.join(folder, name), facecolor="white")
    plt.close(fig)


def model_comparison(results, folder):
    names = list(results)
    f1 = [results[n]["f1"] for n in names]
    acc = [results[n]["accuracy"] for n in names]
    order = np.argsort(f1)
    names = [names[i] for i in order]
    f1 = [f1[i] for i in order]
    acc = [acc[i] for i in order]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(5.8, 0.5 * len(names) + 1.4))
    colors = [MAIN if n == HYBRID else "#b9c0ca" for n in names]
    ax.barh(y, f1, color=colors, height=0.6, edgecolor="white", linewidth=2)
    for i, (v, a) in enumerate(zip(f1, acc)):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace(" (gradient boosting)", "").replace(" (all features)", "") for n in names])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1 score on held-out test pairs (higher is better)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("F1 score: hybrid model vs baselines")
    _save(fig, folder, "model_comparison.png")


def roc(curves, y, folder):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    k = 0
    for name, p in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        from sklearn.metrics import auc
        a = auc(fpr, tpr)
        if name == HYBRID:
            ax.plot(fpr, tpr, color=MAIN, lw=2.4, label=f"{name} (AUC {a:.3f})", zorder=5)
        else:
            ax.plot(fpr, tpr, color=BASE[k % len(BASE)], lw=1.4, ls=["--", ":", "-.", "--", ":"][k % 5],
                    label=f"{name} (AUC {a:.3f})")
            k += 1
    ax.plot([0, 1], [0, 1], color="#cccccc", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on held-out test pairs")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax.grid(True, color=GRID)
    _save(fig, folder, "roc_curves.png")


def confusion(cm, folder):
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap="Blues")
    labels = ["Not duplicate", "Duplicate"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            ax.text(j, i, f"{v:,}\n({v / total:.1%})", ha="center", va="center",
                    color="white" if v > cm.max() * 0.5 else TEXT, fontsize=10, fontweight="bold")
    ax.spines[:].set_visible(False)
    ax.set_title("Confusion matrix (StudyHive hybrid)")
    _save(fig, folder, "confusion_matrix.png")


PRETTY = {
    "word_tfidf_cos": "Word TF-IDF cosine", "char_tfidf_cos": "Character TF-IDF cosine",
    "lsa_cos": "LSA semantic cosine", "sbert_cos": "Sentence-BERT cosine",
    "core_tfidf_cos": "Topic cosine (template removed)", "content_jaccard": "Content-word overlap",
    "core_jaccard": "Topic-word overlap", "idf_weighted_overlap": "Rare-word overlap (IDF)",
    "unshared_content_words": "Unshared content words", "length_ratio": "Length ratio",
    "length_diff": "Length difference", "same_intent": "Same question type",
    "same_first_word": "Same first word", "same_template": "Same template",
    "number_mismatch": "Number mismatch", "proper_noun_jaccard": "Name/term overlap",
    "proper_noun_mismatch": "Name/term mismatch", "negation_mismatch": "Negation mismatch",
    "fuzzy_ratio": "Fuzzy string similarity",
    "lsa_interaction": "Meaning-vector interaction (LSA)",
}


def importance_chart(importance, folder):
    items = sorted(importance.items(), key=lambda x: x[1])
    items = items[-12:]
    names = [PRETTY.get(n, n) for n, _ in items]
    vals = [max(v, 0) for _, v in items]
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(items) + 1.2))
    ax.barh(names, vals, color=MAIN, height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.015, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.2)
    ax.set_xlabel("Drop in F1 when the feature is shuffled")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Which signals the hybrid model relies on")
    _save(fig, folder, "feature_importance.png")


def threshold_chart(y, p, thr, folder, alert=None):
    prec, rec, t = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(t, prec[:-1], color=MAIN, lw=2, label="Precision")
    ax.plot(t, rec[:-1], color=ACCENT, lw=2, label="Recall")
    ax.plot(t, f1[:-1], color=GREEN, lw=2.4, label="F1")
    ax.axvline(thr, color=TEXT2, lw=1, ls="--")
    ax.text(thr + 0.01, 0.05, f"F1-optimal {thr:.2f}", color=TEXT2, fontsize=8.5)
    if alert:
        ax.axvline(alert, color="#d7263d", lw=1, ls="--")
        ax.text(alert + 0.01, 0.13, f"forum alert {alert:.2f}", color="#d7263d", fontsize=8.5)
    ax.set_xlabel("Duplicate-probability threshold")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 1)
    ax.grid(True, color=GRID)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.set_title("Threshold tuning on the dev split", pad=24)
    _save(fig, folder, "threshold_tuning.png")


def templates_chart(top, folder):
    labels = [" ".join(t) for t, _ in top][::-1]
    vals = [c for _, c in top][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.36 * len(labels) + 1.1))
    ax.barh(labels, vals, color=MAIN, height=0.62, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.015, i, f"{v:,}", va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Questions starting with this template")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Learned question templates (removed before topic matching)")
    _save(fig, folder, "question_templates.png")


def make_all(results, curves, y_te, p_te, thr, cm, importance, top_templates,
             y_dev, p_dev, folder, alert=None):
    os.makedirs(folder, exist_ok=True)
    model_comparison(results, folder)
    roc(curves, y_te, folder)
    confusion(cm, folder)
    importance_chart(importance, folder)
    threshold_chart(y_dev, p_dev, thr, folder, alert)
    templates_chart(top_templates, folder)
    print(f"  charts saved to {folder}")
