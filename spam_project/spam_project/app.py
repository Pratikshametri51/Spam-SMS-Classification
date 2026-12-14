"""Streamlit app: EDA, model comparison, written report, live prediction.

Run:  streamlit run app.py
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, OUTPUTS_DIR
from src.data_loader import load_data
from src.eda import (add_features, summary_stats, plot_class_distribution,
                     plot_length_distribution, plot_top_words)
from src.evaluate import plot_confusion_matrix, generate_report

st.set_page_config(page_title="Spam Classifier Comparison", page_icon="📩", layout="wide")


@st.cache_data
def get_data():
    return add_features(load_data())


@st.cache_resource
def get_artifacts():
    if not (MODELS_DIR / "vectorizer.joblib").exists():
        return None
    vec = joblib.load(MODELS_DIR / "vectorizer.joblib")
    test = joblib.load(MODELS_DIR / "test_predictions.joblib")
    names = ["Naive Bayes", "Logistic Regression", "Linear SVM"]
    models = {n: joblib.load(MODELS_DIR / f"{n.replace(' ', '_').lower()}.joblib") for n in names}
    results = pd.read_csv(OUTPUTS_DIR / "comparison_table.csv", index_col="Model")
    return vec, models, test, results


df = get_data()
art = get_artifacts()

st.title("📩 Spam Email (SMS) Classifier Comparison")
st.caption("Naive Bayes vs Logistic Regression vs Linear SVM on the UCI SMS Spam Collection")

if art is None:
    st.error("Models not found. Run `python train.py` first, then reload this page.")
    st.stop()
vec, models, test, results = art
stats = summary_stats(df)

tab1, tab2, tab3, tab4 = st.tabs(["📊 Data analysis", "🏆 Model comparison", "📝 Report", "🔍 Try it live"])

# ---------------- Tab 1: EDA ----------------
with tab1:
    c = st.columns(4)
    c[0].metric("Messages", f"{stats['total']:,}")
    c[1].metric("Spam", f"{stats['spam']:,}")
    c[2].metric("Spam ratio", f"{stats['spam_ratio']:.1%}")
    c[3].metric("Duplicates", stats["duplicates"])

    r1 = st.columns(2)
    r1[0].pyplot(plot_class_distribution(df))
    r1[1].pyplot(plot_length_distribution(df))
    r2 = st.columns(2)
    r2[0].pyplot(plot_top_words(df, "spam"))
    r2[1].pyplot(plot_top_words(df, "ham"))

    st.subheader("Average message features")
    st.dataframe(df.groupby("label")[["length", "digits", "caps"]].mean().round(1)
                 .rename(columns={"length": "Characters", "digits": "Digits", "caps": "Capital letters"}))

# ---------------- Tab 2: Comparison ----------------
with tab2:
    best = results["F1"].idxmax()
    st.success(f"Best overall (by F1): **{best}**")
    fmt = {"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}",
           "Train time (s)": "{:.4f}"}
    st.dataframe(results.style.format(fmt).highlight_max(
        subset=["Accuracy", "Precision", "Recall", "F1"], color="#cdeac0"))

    st.subheader("Metric comparison")
    st.bar_chart(results[["Accuracy", "Precision", "Recall", "F1"]])
    st.caption("Tip: accuracy looks high for every model because only ~13% of messages are spam. "
               "Compare precision and recall instead.")

    st.subheader("Confusion matrices")
    cols = st.columns(3)
    for col, (name, pred) in zip(cols, test["preds"].items()):
        col.pyplot(plot_confusion_matrix(test["y_test"], pred, name))

# ---------------- Tab 3: Report ----------------
with tab3:
    st.header("Short report: which model works best and why")
    st.markdown(generate_report(results, stats["spam_ratio"]))
    st.download_button("⬇️ Download report (.md)",
                       generate_report(results, stats["spam_ratio"]), "report.md")

# ---------------- Tab 4: Live ----------------
with tab4:
    st.write("Type a message and see how each model classifies it.")
    examples = {
        "Spam example": "WINNER!! You have won a £1000 prize. Call 09061701461 now to claim",
        "Ham example": "Hey, are we still meeting for lunch at 1?",
    }
    choice = st.radio("Load an example", ["(custom)"] + list(examples), horizontal=True)
    msg = st.text_area("Message", value=examples.get(choice, ""), height=100)
    if st.button("Classify") and msg.strip():
        X = vec.transform([msg])
        out = []
        for name, m in models.items():
            pred = m.predict(X)[0]
            if hasattr(m, "predict_proba"):
                conf = m.predict_proba(X)[0][1]
                score = f"{conf:.1%} spam probability"
            else:
                score = f"decision score {m.decision_function(X)[0]:+.2f}"
            out.append({"Model": name, "Verdict": "🚫 SPAM" if pred else "✅ HAM", "Confidence": score})
        st.table(pd.DataFrame(out).set_index("Model"))
