"""Exploratory data analysis helpers. Plot functions return matplotlib figures."""
import re
from collections import Counter
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

COLORS = {"ham": "#2a9d8f", "spam": "#e76f51"}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["length"] = out["text"].str.len()
    out["digits"] = out["text"].str.count(r"\d")
    out["caps"] = out["text"].str.count(r"[A-Z]")
    return out


def summary_stats(df: pd.DataFrame) -> dict:
    return {
        "total": len(df),
        "spam": int(df["y"].sum()),
        "ham": int((df["y"] == 0).sum()),
        "spam_ratio": df["y"].mean(),
        "duplicates": int(df.duplicated(subset=["label", "text"]).sum()),
    }


def top_words(texts, n: int = 10):
    counter = Counter()
    for t in texts:
        counter.update(
            w for w in re.findall(r"[a-z]+", t.lower())
            if w not in ENGLISH_STOP_WORDS and len(w) > 2
        )
    return counter.most_common(n)


def plot_class_distribution(df):
    counts = df["label"].value_counts()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(counts.index, counts.values, color=[COLORS[l] for l in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title("Class distribution")
    fig.tight_layout()
    return fig


def plot_length_distribution(df):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for lab in ["ham", "spam"]:
        ax.hist(df[df.label == lab]["length"], bins=40, alpha=0.6, density=True,
                label=lab, color=COLORS[lab])
    ax.set_title("Message length (characters)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_top_words(df, label: str, n: int = 10):
    words = top_words(df[df.label == label]["text"], n)
    w, c = zip(*words)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.barh(w[::-1], c[::-1], color=COLORS[label])
    ax.set_title(f"Top {n} words in {label}")
    fig.tight_layout()
    return fig
