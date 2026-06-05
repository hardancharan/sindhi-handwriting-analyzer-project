import os
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from gensim.models import Word2Vec
import scipy.sparse as sp

os.makedirs("Models/features", exist_ok=True)


FEATURE_INFO = """
┌─────────────────────────────────────────────────────────────────────────┐
│              FEATURE EXTRACTION – METHOD COMPARISON                     │
├─────────────────────┬──────────────────────────┬────────────────────────┤
│  Method             │  Advantages              │  Disadvantages         │
├─────────────────────┼──────────────────────────┼────────────────────────┤
│  TF-IDF             │ Simple, fast, sparse     │ No semantic meaning,   │
│                     │ Works well for           │ ignores word order,    │
│                     │ ML classifiers           │ high-dimensional       │
├─────────────────────┼──────────────────────────┼────────────────────────┤
│  One-Hot Encoding   │ Simple, interpretable    │ Very sparse, no        │
│                     │ No assumptions           │ semantic relationships │
├─────────────────────┼──────────────────────────┼────────────────────────┤
│  Word2Vec (CBOW)    │ Captures context,        │ Needs large corpus,    │
│                     │ dense representations    │ OOV problem            │
├─────────────────────┼──────────────────────────┼────────────────────────┤
│  Word2Vec (SG)      │ Better for rare words,   │ Slower training,       │
│                     │ richer embeddings        │ needs more data        │
└─────────────────────┴──────────────────────────┴────────────────────────┘
"""


class TFIDFExtractor:
    """Fit TF-IDF on training corpus; transform any split."""

    def __init__(self, max_features: int = 20_000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            analyzer="word",
        )

    def fit_transform(self, texts):
        X = self.vectorizer.fit_transform(texts)
        print(f"[TF-IDF] Matrix shape: {X.shape}, density: {X.nnz / (X.shape[0]*X.shape[1]):.4f}")
        return X

    def transform(self, texts):
        return self.vectorizer.transform(texts)

    def save(self, path: str = "Models/features/tfidf.pkl"):
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)
        print(f"[TF-IDF] Saved → {path}")

    @staticmethod
    def load(path: str = "Models/features/tfidf.pkl"):
        with open(path, "rb") as f:
            vec = pickle.load(f)
        extractor = TFIDFExtractor.__new__(TFIDFExtractor)
        extractor.vectorizer = vec
        return extractor


class OneHotLabelEncoder:
    """Encode string labels as one-hot vectors."""

    def __init__(self):
        self.le = LabelEncoder()
        self.ohe = OneHotEncoder(sparse_output=False)

    def fit_transform(self, labels):
        int_labels = self.le.fit_transform(labels).reshape(-1, 1)
        one_hot = self.ohe.fit_transform(int_labels)
        print(f"[OneHot] Classes: {list(self.le.classes_)}")
        return one_hot

    def transform(self, labels):
        int_labels = self.le.transform(labels).reshape(-1, 1)
        return self.ohe.transform(int_labels)

    def inverse_transform(self, one_hot_array):
        int_labels = np.argmax(one_hot_array, axis=1)
        return self.le.inverse_transform(int_labels)

    def save(self, path: str = "Models/features/onehot_encoder.pkl"):
        with open(path, "wb") as f:
            pickle.dump((self.le, self.ohe), f)
        print(f"[OneHot] Saved → {path}")

    @staticmethod
    def load(path: str = "Models/features/onehot_encoder.pkl"):
        with open(path, "rb") as f:
            le, ohe = pickle.load(f)
        enc = OneHotLabelEncoder.__new__(OneHotLabelEncoder)
        enc.le, enc.ohe = le, ohe
        return enc



class Word2VecExtractor:
    """Train Word2Vec (CBOW or Skip-Gram) on tokenised sentences."""

    def __init__(self, vector_size: int = 128, window: int = 5,
                 min_count: int = 2, sg: int = 0, epochs: int = 15):
        """
        sg=0 → CBOW (Continuous Bag of Words)
        sg=1 → Skip-Gram
        """
        self.vector_size = vector_size
        self.sg = sg
        self.model = Word2Vec(
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=sg,
            workers=4,
            epochs=epochs,
        )

    def fit(self, tokenised_sentences: list):
        """tokenised_sentences: list of list of strings."""
        self.model.build_vocab(tokenised_sentences)
        self.model.train(
            tokenised_sentences,
            total_examples=self.model.corpus_count,
            epochs=self.model.epochs,
        )
        mode = "Skip-Gram" if self.sg else "CBOW"
        print(f"[Word2Vec/{mode}] Vocab size: {len(self.model.wv):,} | "
              f"Vector dim: {self.vector_size}")

    def sentence_vector(self, tokens: list) -> np.ndarray:
        """Mean-pool token vectors to get sentence embedding."""
        vecs = [self.model.wv[t] for t in tokens if t in self.model.wv]
        if vecs:
            return np.mean(vecs, axis=0)
        return np.zeros(self.vector_size)

    def transform(self, tokenised_sentences: list) -> np.ndarray:
        """Return (N, vector_size) matrix for a list of token lists."""
        return np.vstack([self.sentence_vector(s) for s in tokenised_sentences])

    def save(self, path: str = "Models/features/word2vec.model"):
        self.model.save(path)
        print(f"[Word2Vec] Saved → {path}")

    @staticmethod
    def load(path: str = "Models/features/word2vec.model"):
        ext = Word2VecExtractor.__new__(Word2VecExtractor)
        ext.model = Word2Vec.load(path)
        ext.vector_size = ext.model.vector_size
        ext.sg = ext.model.sg
        return ext



def extract_all_features(X_train_texts, X_val_texts, X_test_texts,
                         train_tokens, val_tokens, test_tokens,
                         y_train, y_val, y_test):
    """
    Fit all extractors on training data; return feature dicts.
    Returns:
        features dict  → { 'tfidf': {...}, 'w2v_cbow': {...}, 'w2v_sg': {...} }
        encoders dict  → { 'tfidf': extractor, 'cbow': extractor, 'sg': extractor }
        label_enc      → fitted LabelEncoder for integer labels
    """
    print(FEATURE_INFO)
    from sklearn.preprocessing import LabelEncoder as LE
    le = LE()
    y_train_enc = le.fit_transform(y_train)
    y_val_enc   = le.transform(y_val)
    y_test_enc  = le.transform(y_test)

    features = {}
    encoders = {}


    print("\n[STEP] TF-IDF")
    tfidf = TFIDFExtractor(max_features=20_000, ngram_range=(1, 2))
    features["tfidf"] = {
        "X_train": tfidf.fit_transform(X_train_texts),
        "X_val":   tfidf.transform(X_val_texts),
        "X_test":  tfidf.transform(X_test_texts),
        "y_train": y_train_enc, "y_val": y_val_enc, "y_test": y_test_enc,
    }
    tfidf.save()
    encoders["tfidf"] = tfidf


    print("\n[STEP] Word2Vec – CBOW")
    cbow = Word2VecExtractor(vector_size=128, sg=0)
    cbow.fit(train_tokens)
    features["w2v_cbow"] = {
        "X_train": cbow.transform(train_tokens),
        "X_val":   cbow.transform(val_tokens),
        "X_test":  cbow.transform(test_tokens),
        "y_train": y_train_enc, "y_val": y_val_enc, "y_test": y_test_enc,
    }
    cbow.save("Models/features/word2vec_cbow.model")
    encoders["cbow"] = cbow


    print("\n[STEP] Word2Vec – Skip-Gram")
    sg = Word2VecExtractor(vector_size=128, sg=1)
    sg.fit(train_tokens)
    features["w2v_sg"] = {
        "X_train": sg.transform(train_tokens),
        "X_val":   sg.transform(val_tokens),
        "X_test":  sg.transform(test_tokens),
        "y_train": y_train_enc, "y_val": y_val_enc, "y_test": y_test_enc,
    }
    sg.save("Models/features/word2vec_sg.model")
    encoders["sg"] = sg

    print("\n[Features] ✓ All feature extractors fitted & saved.")
    return features, encoders, le


if __name__ == "__main__":
    from preprocessing import load_dataset, preprocess_dataframe, split_dataset, DATA_PATH

    df = load_dataset(DATA_PATH)
    df = preprocess_dataframe(df)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(df)

    def to_tokens(texts):
        return [t.split() for t in texts]

    features, encoders, le = extract_all_features(
        X_train, X_val, X_test,
        to_tokens(X_train), to_tokens(X_val), to_tokens(X_test),
        y_train, y_val, y_test,
    )
    print("\nFeature keys:", list(features.keys()))
    print("TF-IDF train shape:", features["tfidf"]["X_train"].shape)
    print("CBOW  train shape:", features["w2v_cbow"]["X_train"].shape)
    print("[Done] feature_extraction.py complete.")
