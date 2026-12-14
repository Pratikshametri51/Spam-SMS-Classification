# Spam SMS Classifier Comparison

Compares Naive Bayes, Logistic Regression and Linear SVM on the UCI SMS Spam Collection.

## Setup (VS Code terminal)
```bash
python -m venv venv
venv\Scripts\activate        # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
Select the `venv` interpreter in VS Code (Ctrl+Shift+P -> "Python: Select Interpreter").

## Run
```bash
python train.py              # trains models, saves to models/ and outputs/
streamlit run app.py         # opens the web app
python predict.py "Free prize, call now!"   # optional CLI prediction
```

## Structure
```
spam_project/
  data/sms.csv           dataset (tab-separated: label, text)
  src/config.py          paths and constants
  src/data_loader.py     load data
  src/eda.py             analysis + plots
  src/preprocess.py      split + TF-IDF
  src/models.py          the 3 classifiers
  src/evaluate.py        metrics, confusion matrices, auto-written report
  train.py               training pipeline
  predict.py             command-line prediction
  app.py                 Streamlit app
```
