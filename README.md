https://churnprediction-2901.streamlit.app/

# 🏦 Bank Customer Churn Prediction

## 📌 Project Overview

This project predicts whether a bank customer is likely to leave the bank or continue using its services using Machine Learning Classification.

The project uses customer information such as Credit Score, Geography, Gender, Age, Balance, Tenure, Number of Products, and Estimated Salary to predict customer churn.

## 🎯 Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Understand customer churn patterns.
- Clean and preprocess the dataset.
- Apply One-Hot Encoding to categorical features.
- Apply Standard Scaling to numerical features.
- Train a Logistic Regression classification model.
- Evaluate model performance.
- Predict customer churn using a Streamlit web application.

## 📂 Dataset

**Dataset Name:** Churn_Modelling.csv

**Target Variable:** `Exited`

- `0` = Customer Stayed
- `1` = Customer Exited

### Features

| Feature | Description |
|---|---|
| CreditScore | Customer credit score |
| Geography | Customer location |
| Gender | Customer gender |
| Age | Customer age |
| Tenure | Years with the bank |
| Balance | Bank account balance |
| NumOfProducts | Number of bank products |
| HasCrCard | Credit card ownership |
| IsActiveMember | Active membership status |
| EstimatedSalary | Customer estimated salary |
| Exited | Customer churn status |

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## ⚙️ Data Preprocessing

- Removed unnecessary columns:
  - RowNumber
  - CustomerId
  - Surname
- Separated independent and dependent variables.
- Applied OneHotEncoder to Geography and Gender.
- Applied StandardScaler to numerical features.
- Split data into training and testing sets.

## 🤖 Machine Learning Algorithm

**Logistic Regression**

Logistic Regression is a supervised classification algorithm used to predict whether a customer will leave the bank or stay.

## 📊 Model Evaluation Metrics

- Accuracy Score
- Precision Score
- Recall Score
- F1 Score
- Confusion Matrix
- Classification Report

## 📈 Streamlit Application Features

1. Dashboard – Dataset overview and customer statistics.
2. EDA – Visual analysis of customer churn.
3. Model Training – Logistic Regression model training.
4. Model Evaluation – Performance metrics and confusion matrix.
5. Prediction – Predict churn for an individual customer.
6. Bulk Prediction – Upload CSV and predict multiple customers.

## 📁 Project Structure

```text
Churn_prediction/
│
├── streamlit.py
├── Churn_Modelling.csv
├── churn_model.pkl
├── requirements.txt
└── README.md

## 🎯 Output

The application predicts whether a bank customer is likely to:

- Stay with the bank.
- Exit the bank.

It also displays the predicted churn probability.

## 👨‍💻 Author

**Jeevan Khevalkar**

BCA Graduate | Aspiring Data Analyst & Data Scientist
