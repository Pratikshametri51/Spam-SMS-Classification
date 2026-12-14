"""The three classifiers being compared."""
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from .config import RANDOM_STATE


def get_models() -> dict:
    return {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(max_iter=1000, C=10, random_state=RANDOM_STATE),
        "Linear SVM": LinearSVC(C=1, random_state=RANDOM_STATE),
    }
