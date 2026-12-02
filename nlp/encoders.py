"""
Sentence encoders.

Three views of a question, from surface form to meaning:

1. Word TF-IDF       - which words are used (1-2 grams)
2. Character TF-IDF  - robust to typos and word forms ("prepare"/"preparation")
3. Semantic vectors  - meaning:
       * Sentence-BERT (all-MiniLM-L6-v2) when installed, otherwise
       * LSA: truncated SVD of TF-IDF (latent semantic analysis)

All vectors are L2-normalised, so a dot product is a cosine similarity.
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import clean


def sbert_available():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


class Encoders:

    def __init__(self, lsa_components=200, use_sbert=True, sbert_model="all-MiniLM-L6-v2"):
        self.lsa_components = lsa_components
        self.use_sbert = use_sbert and sbert_available()
        self.sbert_model_name = sbert_model
        self._sbert = None

        self.word = TfidfVectorizer(
            preprocessor=clean, ngram_range=(1, 2), min_df=2,
            max_features=200000, sublinear_tf=True,
            token_pattern=r"(?u)\b[a-z0-9][a-z0-9'+#]*\b",
        )
        self.char = TfidfVectorizer(
            preprocessor=clean, analyzer="char_wb", ngram_range=(3, 5),
            min_df=3, max_features=300000, sublinear_tf=True,
        )
        # LSA uses its own compact unigram vocabulary, so the SVD
        # projection matrix stays small (components x 30,000 words).
        self.lsa_tfidf = TfidfVectorizer(
            preprocessor=clean, ngram_range=(1, 1), min_df=3,
            max_features=30000, sublinear_tf=True,
            token_pattern=r"(?u)\b[a-z0-9][a-z0-9'+#]*\b",
        )
        self.svd = TruncatedSVD(n_components=lsa_components, random_state=42)

    # ---------------- fitting ----------------
    def fit(self, questions):
        print(f"  fitting word TF-IDF on {len(questions):,} questions...")
        w = self.word.fit_transform(questions)
        print(f"  fitting character TF-IDF...")
        self.char.fit(questions)
        print(f"  fitting LSA ({self.lsa_components} dimensions)...")
        self.svd.fit(self.lsa_tfidf.fit_transform(questions))
        self.svd.components_ = self.svd.components_.astype(np.float32)
        # sklearn keeps every discarded rare term; not needed after fitting
        for v in (self.word, self.char, self.lsa_tfidf):
            v.stop_words_ = None
        return self

    # ---------------- encoding ----------------
    def word_vec(self, texts):
        return self.word.transform(texts)

    def char_vec(self, texts):
        return self.char.transform(texts)

    def lsa_vec(self, texts):
        return normalize(self.svd.transform(self.lsa_tfidf.transform(texts))).astype(np.float32)

    def sbert(self):
        if self._sbert is None:
            from sentence_transformers import SentenceTransformer
            print(f"  loading Sentence-BERT model '{self.sbert_model_name}'...")
            self._sbert = SentenceTransformer(self.sbert_model_name)
        return self._sbert

    def sbert_vec(self, texts, show_progress=False):
        if not self.use_sbert:
            return None
        emb = self.sbert().encode(
            list(texts), batch_size=128, normalize_embeddings=True,
            show_progress_bar=show_progress, convert_to_numpy=True,
        )
        return emb.astype(np.float32)

    def encode(self, texts, show_progress=False):
        """All views for a list of texts."""
        w = self.word_vec(texts)
        return {
            "word": w,
            "char": self.char_vec(texts),
            "lsa": self.lsa_vec(texts),
            "sbert": self.sbert_vec(texts, show_progress),
        }

    @property
    def semantic_name(self):
        return "Sentence-BERT" if self.use_sbert else "LSA"

    # ---------------- pickling ----------------
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sbert"] = None          # never pickle the neural model
        return state
