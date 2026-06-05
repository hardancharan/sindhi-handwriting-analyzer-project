import os
import re
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

MAX_LEN = 128
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
RANDOM_SEED = 42
DATA_PATH = "Dataset/sindhi_handwriting_dataset.csv"
OUTPUT_DIR = "Results/EDA"

os.makedirs(OUTPUT_DIR, exist_ok=True)

SINDHI_STOPWORDS = {
    "آهي", "ته", "جو", "جي", "جا", "جون", "ڏي", "۾", "تي", "هن",
    "هو", "هي", "هاڻي", "ان", "کي", "پر", "ڪن", "هڪ", "سان",
    "کان", "۽", "يا", "جيڪو", "جيڪا", "جيڪي", "ڪو", "ڪا", "ڪي",
    "اهو", "اها", "اهي", "وري", "ڪڏهن", "ڪٿي", "ڇو", "ڪيئن"
}


def load_dataset(path: str) -> pd.DataFrame:
    """Load CSV dataset and perform basic validation."""
    if not os.path.exists(path):
        print(f"[INFO] Dataset not found at '{path}'. Generating synthetic demo data …")
        df = _generate_synthetic_data()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"[INFO] Synthetic dataset saved → {path}")
        return df

    df = pd.read_csv(path, encoding="utf-8")
    print(f"[OK] Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def _generate_synthetic_data(n: int = 10000) -> pd.DataFrame:
    """Create a toy Sindhi handwriting dataset for demo purposes."""
    classes = [
        "الف", "ب", "پ", "ت", "ٺ", "ث", "ج", "ڄ", "چ", "ڇ",
        "ح", "خ", "د", "ڌ", "ذ", "ر", "ڙ", "ز", "س", "ش"
    ]

    sentences = [
        "هي هڪ سٺو ڪتاب آهي",
        "سنڌي ٻولي ۾ لکڻ سکو",
        "پاڻي پيو، سٺو ٿيو",
        "هوء هڪ ذهين شاگرد آهي",
        "اڄ موسم ٺيڪ آهي",
        "ڪتاب ٽيبل تي آهي",
        "مان اسڪول ويندس",
        "هو بازار ويو",
        "منهنجو گهر وڏو آهي",
        "سنڌ جي ماٽي سونهري آهي",
    ]

    np.random.seed(RANDOM_SEED)

    texts = np.random.choice(sentences, n)
    labels = np.random.choice(classes, n)

    return pd.DataFrame({
        "text": texts,
        "label": labels
    })


def analyse_dataset(df: pd.DataFrame) -> dict:
    """Compute and print dataset statistics; return stats dict."""
    stats = {}

    print("\n" + "=" * 60)
    print("DATASET ANALYSIS")
    print("=" * 60)

    stats["rows"], stats["cols"] = df.shape
    print(f"Total samples : {stats['rows']:,}")
    print(f"Columns : {list(df.columns)}")

    missing = df.isnull().sum()
    stats["missing"] = missing.to_dict()
    print(f"\nMissing values:\n{missing}")

    dups = df.duplicated().sum()
    stats["duplicates"] = int(dups)
    print(f"\nDuplicate rows : {dups}")

    if "label" in df.columns:
        dist = df["label"].value_counts()
        stats["class_distribution"] = dist.to_dict()
        stats["num_classes"] = len(dist)

        print(f"\nNumber of classes : {stats['num_classes']}")
        print(f"Class distribution (top 5):\n{dist.head()}")

    if "text" in df.columns:
        df["text_len"] = df["text"].astype(str).apply(len)

        stats["text_len"] = {
            "min": int(df["text_len"].min()),
            "max": int(df["text_len"].max()),
            "mean": round(df["text_len"].mean(), 2),
            "median": float(df["text_len"].median()),
        }

        print(f"\nText length stats: {stats['text_len']}")

    return stats


def remove_urls(text: str) -> str:
    return re.sub(r"https?://\S+|www\.\S+", "", text)


def remove_punctuation(text: str) -> str:
    return re.sub(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]", "", text)


def lowercase(text: str) -> str:
    return text.lower()


def clean_text(text: str) -> str:
    """Apply full cleaning pipeline to a single string."""
    text = str(text)
    text = remove_urls(text)
    text = remove_punctuation(text)
    text = lowercase(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list:
    """Simple whitespace tokenizer."""
    return text.split()


SINDHI_SUFFIXES = ["ائين", "ائون", "ايو", "ايل", "وارو", "واري"]


def sindhi_stem(word: str) -> str:
    for suffix in SINDHI_SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            return word[:-len(suffix)]
    return word


def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in SINDHI_STOPWORDS]


PAD_TOKEN = "<PAD>"


def pad_truncate(tokens: list, max_len: int = MAX_LEN) -> list:
    if len(tokens) >= max_len:
        return tokens[:max_len]

    return tokens + [PAD_TOKEN] * (max_len - len(tokens))


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the complete preprocessing pipeline."""
    print("\n[Pipeline] Cleaning …")
    df["cleaned"] = df["text"].apply(clean_text)

    print("[Pipeline] Tokenising …")
    df["tokens"] = df["cleaned"].apply(tokenize)

    print("[Pipeline] Stemming …")
    df["tokens"] = df["tokens"].apply(
        lambda toks: [sindhi_stem(t) for t in toks]
    )

    print("[Pipeline] Removing stopwords …")
    df["tokens"] = df["tokens"].apply(remove_stopwords)

    print("[Pipeline] Padding / truncating …")
    df["padded"] = df["tokens"].apply(
        lambda t: pad_truncate(t, MAX_LEN)
    )

    print("[Pipeline] ✓ Preprocessing complete.")
    return df


def split_dataset(df: pd.DataFrame):
    X = np.array(df["cleaned"].tolist())
    y = np.array(df["label"].tolist())

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X,
        y,
        test_size=(1 - TRAIN_FRAC),
        random_state=RANDOM_SEED,
        stratify=y
    )

    split_ratio = TEST_FRAC / (VAL_FRAC + TEST_FRAC)

    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp,
        y_tmp,
        test_size=split_ratio,
        random_state=RANDOM_SEED,
        stratify=y_tmp
    )

    print(f"\nTrain : {len(X_train):,} samples")
    print(f"Val : {len(X_val):,} samples")
    print(f"Test : {len(X_test):,} samples")

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


if __name__ == "__main__":
    df = load_dataset(DATA_PATH)

    stats = analyse_dataset(df)

    with open(
        f"{OUTPUT_DIR}/dataset_stats.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(stats, f, indent=2, default=str)

    df = preprocess_dataframe(df)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(df)

    os.makedirs("Dataset/splits", exist_ok=True)

    for name, X, y in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test)
    ]:
        split_df = pd.DataFrame({
            "text": X,
            "label": y
        })

        split_df.to_csv(
            f"Dataset/splits/{name}.csv",
            index=False,
            encoding="utf-8"
        )

        print(f"[Split] Saved Dataset/splits/{name}.csv")

    df.to_csv(
        "Dataset/preprocessed.csv",
        index=False,
        encoding="utf-8"
    )

    print("\n[Done] preprocessing.py complete.")
    