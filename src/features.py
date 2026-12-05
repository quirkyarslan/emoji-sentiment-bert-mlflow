"""Feature extractors used by the ML classifiers (paper Section "Feature extraction methods").

TF-IDF comes from scikit-learn (TfidfVectorizer). Word2Vec is wrapped here as a
scikit-learn transformer so that a complete text -> label pipeline
(features + SMOTE + classifier) can be logged to MLflow as one model.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    """Train Word2Vec (300-d, as in the paper) on the training tweets and
    represent each tweet by the mean of its word vectors."""

    def __init__(self, vector_size=300, window=5, min_count=2, sg=1, epochs=20, seed=42):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.sg = sg              # 1 = skip-gram, 0 = CBOW
        self.epochs = epochs
        self.seed = seed

    def fit(self, X, y=None):
        from gensim.models import Word2Vec
        sentences = [str(t).split() for t in X]
        self.w2v_ = Word2Vec(sentences, vector_size=self.vector_size, window=self.window,
                             min_count=self.min_count, sg=self.sg, epochs=self.epochs,
                             seed=self.seed, workers=1)
        return self

    def transform(self, X):
        kv = self.w2v_.wv
        out = np.zeros((len(X), self.vector_size), dtype=np.float32)
        for i, t in enumerate(X):
            vecs = [kv[w] for w in str(t).split() if w in kv]
            if vecs:
                out[i] = np.mean(vecs, axis=0)
        return out
