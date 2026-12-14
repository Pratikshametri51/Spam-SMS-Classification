
# Spam SMS Classification Using Machine Learning

## Project Overview
This project uses Machine Learning algorithms to classify SMS messages as Spam or Ham (Legitimate messages).

The system uses TF-IDF text vectorization and compares three machine learning algorithms to identify spam messages.

## Objectives
- Analyse SMS messages and identify spam patterns.
- Preprocess text data for machine learning.
- Train multiple classification models.
- Compare model performance.
- Predict whether a new SMS message is Spam or Ham.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Dataset
The project uses the SMS Spam Collection dataset.

- Total messages: 5,572
- Ham messages: 4,825
- Spam messages: 747

## Machine Learning Algorithms
1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine (SVM)

## Model Performance

| Model | Accuracy | F1-score |
|---|---:|---:|
| Naive Bayes | 98.12% | 92.58% |
| Logistic Regression | 97.67% | 90.65% |
| Linear SVM | 98.03% | 92.20% |

## Project Features
- Exploratory Data Analysis
- Text preprocessing
- TF-IDF feature extraction
- Multiple model comparison
- Confusion matrix evaluation
- Live SMS spam prediction
- Streamlit dashboard

## Project Structure
- data/ - Dataset
- src/ - Python modules
- models/ - Trained models
- outputs/ - Evaluation results
- train.py - Model training
- predict.py - SMS prediction
- app.py - Streamlit application

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Train the models:

```bash
python train.py
```

Run the application:

```bash
streamlit run app.py
```

## Project Documentation
- Project Report (PDF)
- Project Presentation (PPT)
- Complete Source Code (ZIP)

## Conclusion
The project demonstrates how machine learning and natural language processing techniques can be used to identify unwanted SMS messages.

## Author
Your Name

## License
For academic and educational purposes.
