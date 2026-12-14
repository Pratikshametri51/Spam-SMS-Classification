"""Load the SMS Spam Collection (tab-separated: label <TAB> text)."""
import pandas as pd
from .config import DATA_PATH


def load_data(path=DATA_PATH, drop_duplicates: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"])
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    df["y"] = (df["label"] == "spam").astype(int)
    return df
