"""Train all models, evaluate them and save everything the app needs.

Run:  python train.py
"""
import joblib
from src.config import MODELS_DIR, OUTPUTS_DIR
from src.data_loader import load_data
from src.preprocess import split_data, build_vectorizer
from src.models import get_models
from src.evaluate import evaluate_models


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    vec = build_vectorizer()
    Xtr, Xte = vec.fit_transform(X_train), vec.transform(X_test)

    models = get_models()
    results, preds = evaluate_models(models, Xtr, y_train, Xte, y_test)

    print(results.round(4).to_string())
    results.to_csv(OUTPUTS_DIR / "comparison_table.csv")

    joblib.dump(vec, MODELS_DIR / "vectorizer.joblib")
    for name, model in models.items():
        joblib.dump(model, MODELS_DIR / f"{name.replace(' ', '_').lower()}.joblib")
    joblib.dump({"y_test": y_test.to_numpy(), "preds": preds}, MODELS_DIR / "test_predictions.joblib")
    print(f"\nSaved models to {MODELS_DIR}")


if __name__ == "__main__":
    main()
