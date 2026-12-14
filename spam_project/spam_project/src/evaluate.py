"""Evaluation metrics, plots and the auto-generated written report."""
import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)


def evaluate_models(models, Xtr, ytr, Xte, yte):
    """Fit each model; return (results DataFrame, dict of predictions)."""
    rows, preds = [], {}
    for name, model in models.items():
        t = time.perf_counter()
        model.fit(Xtr, ytr)
        train_time = time.perf_counter() - t
        p = model.predict(Xte)
        preds[name] = p
        tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(yte, p),
            "Precision": precision_score(yte, p),
            "Recall": recall_score(yte, p),
            "F1": f1_score(yte, p),
            "False Positives": int(fp),
            "False Negatives": int(fn),
            "Train time (s)": train_time,
        })
    return pd.DataFrame(rows).set_index("Model"), preds


def plot_confusion_matrix(yte, pred, title=""):
    fig, ax = plt.subplots(figsize=(3.6, 3.3))
    ConfusionMatrixDisplay(confusion_matrix(yte, pred),
                           display_labels=["ham", "spam"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def generate_report(results: pd.DataFrame, spam_ratio: float) -> str:
    """Build a markdown report from the actual numbers (updates if you retrain)."""
    best = results["F1"].idxmax()
    b = results.loc[best]
    worst_recall = results["Recall"].idxmin()
    fastest = results["Train time (s)"].idxmin()
    runner = results["F1"].drop(best).idxmax()
    gap = b["F1"] - results.loc[runner, "F1"]
    fp_equal = results["False Positives"].nunique() == 1

    lines = [
        "### 1. Objective",
        "Compare three classifiers (Naive Bayes, Logistic Regression, Linear SVM) for "
        "detecting spam SMS messages, using TF-IDF features of words and word pairs.",
        "",
        "### 2. Data findings",
        f"- Only **{spam_ratio:.1%}** of messages are spam, so the dataset is **imbalanced**. "
        f"A model that always predicts 'ham' would already score about {1 - spam_ratio:.0%} accuracy, "
        "which is why accuracy alone is misleading here.",
        "- Spam messages are much longer and contain far more digits and capital letters "
        "(phone numbers, prices, shouting like 'FREE', 'WIN').",
        "- Spam vocabulary is dominated by call-to-action words (free, txt, claim, prize, reply); "
        "ham is everyday conversational language.",
        "",
        "### 3. Results",
        f"**{best}** is the best model overall, with F1 = {b['F1']:.3f}, precision = {b['Precision']:.3f}, "
        f"recall = {b['Recall']:.3f} and accuracy = {b['Accuracy']:.3f}.",
        "",
    ]
    if fp_equal:
        lines.append(
            f"All three models wrongly flagged the same number of real messages as spam "
            f"({int(results['False Positives'].iloc[0])}), so precision is nearly identical. "
            "The difference between them is **recall**: how much spam slips through."
        )
    else:
        lines.append("Models differ in both precision (real messages wrongly blocked) and recall (spam missed).")
    lines += [
        f"{best} missed {int(b['False Negatives'])} spam messages; "
        f"{worst_recall} had the lowest recall ({results.loc[worst_recall, 'Recall']:.3f}).",
        "",
        "### 4. Why this model works best",
    ]
    if best == "Naive Bayes":
        lines.append("Spam is largely identified by the presence of particular trigger words, which is exactly "
                     "what Naive Bayes models: it multiplies independent word likelihoods. With a small dataset "
                     "and thousands of sparse features, its strong simplifying assumption acts as useful "
                     "regularisation, so it generalises well and trains almost instantly.")
    elif best == "Linear SVM":
        lines.append("Text data in TF-IDF space is high-dimensional and close to linearly separable. A linear SVM "
                     "finds the maximum-margin boundary in that space, which handles many sparse features well.")
    else:
        lines.append("Logistic Regression gives well-calibrated probabilities and handles correlated word features "
                     "well, making it a strong and interpretable choice.")
    lines += [
        "",
        f"The margin is small (F1 gap to {runner}: {gap:.3f}), so on this dataset the three models are "
        f"close. {fastest} was the fastest to train.",
        "",
        "### 5. Recommendation",
        "For a spam filter, **precision matters most** because blocking a real message is worse than letting "
        f"one spam through. Since precision is similar across models, choose **{best}** for its best recall/F1 balance.",
        "",
        "### 6. Limitations",
        "- Small dataset (~5.5k messages), single train/test split (no cross-validation).",
        "- Contains duplicate messages, which can leak between train and test and slightly inflate scores.",
        "- Messages are from one period and region; modern spam may look different.",
    ]
    return "\n".join(lines)
