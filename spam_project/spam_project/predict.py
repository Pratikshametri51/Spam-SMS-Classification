"""Command-line prediction.  Usage:  python predict.py "your message here" """
import sys
import joblib
from src.config import MODELS_DIR


def load_model(name="Naive Bayes"):
    vec = joblib.load(MODELS_DIR / "vectorizer.joblib")
    model = joblib.load(MODELS_DIR / f"{name.replace(' ', '_').lower()}.joblib")
    return vec, model


def classify(text, name="Naive Bayes"):
    vec, model = load_model(name)
    return "SPAM" if model.predict(vec.transform([text]))[0] == 1 else "HAM"


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) or "Free entry! Text WIN to 80086 to claim your prize"
    print(classify(msg), "<-", msg)
