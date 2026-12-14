"""Train/test split and text vectorisation."""
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from .config import RANDOM_STATE, TEST_SIZE


def split_data(df):
    """Stratified split keeps the same spam ratio in train and test."""
    return train_test_split(
        df["text"], df["y"], test_size=TEST_SIZE,
        stratify=df["y"], random_state=RANDOM_STATE,
    )


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True, stop_words="english",
        ngram_range=(1, 2), min_df=2, sublinear_tf=True,
    )
