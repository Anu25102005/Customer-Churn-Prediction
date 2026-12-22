# ChurnIQ – Customer Churn Prediction System

An end-to-end Machine Learning application that predicts customer churn using telecom customer data. ChurnIQ provides an interactive Streamlit dashboard for customer churn prediction, analytics, and model insights.

## Features

- Customer churn prediction using Machine Learning.
- Comparison of Logistic Regression, Random Forest, and XGBoost.
- Automated data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Churn probability and prediction insights.
- Model evaluation using Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Interactive Streamlit dashboard.
- Visualizations for customer churn patterns and feature importance.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Project Structure

```text
Customer-Churn-Prediction/
├── data/
├── models/
│   ├── churn_model.joblib
│   └── schema.json
├── outputs/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── roc_curves.png
│   └── EDA visualizations
├── app.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Machine Learning Models

Three classification algorithms are evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

**Selected Model:** Random Forest

**Evaluation Results:**
- Accuracy: 75.59%
- Precision: 52.71%
- Recall: 78.07%
- F1-score: 62.93%
- ROC-AUC: 84.28%

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd Customer-Churn-Prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train.py
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

## Project Objective

The objective of ChurnIQ is to identify customers who are likely to discontinue telecom services and provide data-driven insights that can help businesses understand customer churn patterns and improve customer retention strategies.

## Author

Anu A

GitHub: https://github.com/Anu25102005