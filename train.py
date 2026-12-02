"""
Train and evaluate the StudyHive duplicate-question detector.

Run once before starting the app:   python train.py

Steps
 1. Load GLUE QQP (train + validation splits)
 2. Split: train pairs / dev pairs (threshold tuning) / test pairs (official validation split)
 3. Fit encoders (word TF-IDF, char TF-IDF, LSA, optional Sentence-BERT)
 4. Learn question templates and the next-word suggester
 5. Build pair features and train the hybrid gradient-boosted classifier
 6. Compare against single-signal baselines and a linear model
 7. Save metrics, charts, error examples and the model bundle
 8. Seed the forum database with student-related questions
"""

import setup_check  # noqa: F401  (installs missing packages first)

import json
import os
import pickle
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import forum_db
from data_loader import load_qqp
from nlp.duplicate_model import DuplicateClassifier
from nlp.encoders import Encoders
from nlp.features import PairFeaturizer
from nlp.suggester import NGramSuggester
from nlp.templates import TemplateStripper


def step(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "threshold": float(thr),
    }


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = int(np.argmax(f1[:-1]))
    return float(thr[i])


def main():
    t0 = time.time()
    rng = np.random.RandomState(config.RANDOM_SEED)
    for d in (config.MODEL_DIR, config.RESULTS_DIR, config.CHART_DIR):
        os.makedirs(d, exist_ok=True)

    # ------------------------------------------------------------
    step("STEP 1: LOAD DATA")
    train_df, val_df = load_qqp()

    # ------------------------------------------------------------
    step("STEP 2: SPLIT DATA")
    order = rng.permutation(len(train_df))
    tr = train_df.iloc[order[:config.TRAIN_PAIRS]].reset_index(drop=True)
    dev = train_df.iloc[order[config.TRAIN_PAIRS:config.TRAIN_PAIRS + config.DEV_PAIRS]].reset_index(drop=True)
    te = val_df.sample(n=min(config.TEST_PAIRS, len(val_df)),
                       random_state=config.RANDOM_SEED).reset_index(drop=True)
    print(f"  train pairs: {len(tr):,}   dev pairs: {len(dev):,}   "
          f"test pairs (official validation split): {len(te):,}")

    questions = list(dict.fromkeys(list(train_df["question1"]) + list(train_df["question2"])))
    rng.shuffle(questions)
    fit_questions = questions[:config.ENCODER_SENTENCES]

    # ------------------------------------------------------------
    step("STEP 3: FIT ENCODERS")
    enc = Encoders(config.LSA_COMPONENTS, config.USE_SBERT, config.SBERT_MODEL)
    print(f"  semantic encoder: {enc.semantic_name}")
    enc.fit(fit_questions)

    # ------------------------------------------------------------
    step("STEP 4: QUESTION TEMPLATES + NEXT-WORD SUGGESTER")
    tpl = TemplateStripper().fit(fit_questions)
    print(f"  learned {len(tpl.templates)} question templates, e.g.:")
    for t, c in tpl.top(8):
        print(f"    {' '.join(t):35s} {c:,}")
    sug = NGramSuggester().fit(fit_questions)
    print(f"  suggester: {len(sug.uni):,} words, {len(sug.tri):,} trigram contexts")

    # ------------------------------------------------------------
    step("STEP 5: BUILD PAIR FEATURES")
    print("  (this is the slowest step: about 1-5 minutes depending on your computer)", flush=True)
    feat = PairFeaturizer(enc, tpl)

    def featurise(df, name):
        t = time.time()
        X = feat.transform(df["question1"], df["question2"])
        print(f"  {name:5s}: {X.shape[0]:,} pairs x {X.shape[1]} features ({time.time() - t:.0f}s)")
        return X, df["label"].values

    X_tr, y_tr = featurise(tr, "train")
    X_dev, y_dev = featurise(dev, "dev")
    X_te, y_te = featurise(te, "test")

    # ------------------------------------------------------------
    step("STEP 6: TRAIN HYBRID CLASSIFIER")
    print("  (training takes about 1-3 minutes)", flush=True)
    model = DuplicateClassifier(feat, config.RANDOM_SEED).fit(X_tr, y_tr)
    thr, dev_f1 = model.tune_threshold(X_dev, y_dev)
    print(f"  gradient boosting iterations: {model.clf.n_iter_}")
    print(f"  tuned threshold on dev: {thr:.3f} (dev F1 = {dev_f1:.3f})")

    # ------------------------------------------------------------
    step("STEP 7: EVALUATE ON HELD-OUT TEST PAIRS")
    names = feat.names
    results = {}
    curves = {}

    def add(name, p_dev, p_te):
        t = best_threshold(y_dev, p_dev)
        results[name] = metrics(y_te, p_te, t)
        curves[name] = p_te

    col = {n: i for i, n in enumerate(names)}
    add("Word TF-IDF cosine", X_dev[:, col["word_tfidf_cos"]], X_te[:, col["word_tfidf_cos"]])
    add("Character TF-IDF cosine", X_dev[:, col["char_tfidf_cos"]], X_te[:, col["char_tfidf_cos"]])
    add("LSA semantic cosine", X_dev[:, col["lsa_cos"]], X_te[:, col["lsa_cos"]])
    if "sbert_cos" in col:
        add("Sentence-BERT cosine", X_dev[:, col["sbert_cos"]], X_te[:, col["sbert_cos"]])
    lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
    add("Logistic regression (all features)", lin.predict_proba(X_dev)[:, 1], lin.predict_proba(X_te)[:, 1])
    p_te = model.proba(X_te)
    results["StudyHive hybrid (gradient boosting)"] = metrics(y_te, p_te, model.threshold)
    alert_metrics = metrics(y_te, p_te, config.ALERT_THRESHOLD)
    print(f"  forum alert threshold {config.ALERT_THRESHOLD}: precision "
          f"{alert_metrics['precision']:.3f}, recall {alert_metrics['recall']:.3f}")
    curves["StudyHive hybrid (gradient boosting)"] = p_te

    print(f"\n  {'Method':40s} {'Acc':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'AUC':>7s}")
    print("  " + "-" * 78)
    for name, m in results.items():
        print(f"  {name:40s} {m['accuracy']:7.3f} {m['precision']:7.3f} "
              f"{m['recall']:7.3f} {m['f1']:7.3f} {m['roc_auc']:7.3f}")

    print("\n  computing feature importance (permutation on dev)...")
    sub = rng.choice(len(X_dev), size=min(4000, len(X_dev)), replace=False)
    importance = model.feature_importance(X_dev[sub], y_dev[sub])

    # error analysis
    pred = (p_te >= model.threshold).astype(int)
    fp = np.where((pred == 1) & (y_te == 0))[0]
    fn = np.where((pred == 0) & (y_te == 1))[0]
    pick = lambda idx: [{"q1": te["question1"][i], "q2": te["question2"][i],
                         "probability": round(float(p_te[i]), 3)} for i in idx[:6]]
    errors = {"false_positives": pick(fp[np.argsort(-p_te[fp])]),
              "false_negatives": pick(fn[np.argsort(p_te[fn])])}

    # template-stripping example used on the dashboard
    examples = [
        "What is the best way to learn Python for data science?",
        "How can I prepare for the GRE in two months?",
        "What are some tips to get an internship at Google?",
    ]
    template_examples = [{"question": q, "template": tpl.split(q)[0],
                          "core": " ".join(tpl.core(q))} for q in examples]

    # ------------------------------------------------------------
    step("STEP 8: SAVE CHARTS, METRICS AND MODEL")
    import charts
    charts.make_all(results, curves, y_te, p_te, model.threshold,
                    confusion_matrix(y_te, pred), importance, tpl.top(12),
                    y_dev, model.proba(X_dev), config.CHART_DIR, config.ALERT_THRESHOLD)

    summary = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "semantic": enc.semantic_name,
        "train_pairs": len(tr), "dev_pairs": len(dev), "test_pairs": len(te),
        "duplicate_rate_test": float(y_te.mean()),
        "features": names,
        "threshold": model.threshold,
        "alert": alert_metrics,
        "results": results,
        "importance": importance,
        "errors": errors,
        "templates": [[" ".join(t), c] for t, c in tpl.top(15)],
        "template_examples": template_examples,
        "train_seconds": round(time.time() - t0),
    }
    with open(os.path.join(config.RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    bundle = {"encoders": enc, "templates": tpl, "featurizer": feat, "model": model,
              "suggester": sug, "meta": {k: summary[k] for k in
                                         ("trained_at", "semantic", "threshold", "train_pairs")}}
    with open(os.path.join(config.MODEL_DIR, "studyhive_model.pkl"), "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  model saved to {config.MODEL_DIR}")

    # ------------------------------------------------------------
    step("STEP 9: SEED THE FORUM")
    n, d = forum_db.seed(train_df, val_df, config.SEED_QUESTIONS, config.RANDOM_SEED)
    print(f"  forum created with {n:,} student questions ({d} demo paraphrase pairs)")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes. Start the app with:  python app.py")


if __name__ == "__main__":
    main()
