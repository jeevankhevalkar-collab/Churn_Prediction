import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Customer Churn Prediction", page_icon="📊", layout="wide"
)

st.title("🏦 Bank Customer Churn Prediction")
st.write("Classification using Logistic Regression")

# ---------------- PATH ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "Churn_Modelling.csv")
MODEL_PATH = os.path.join(BASE_DIR, "churn_model.pkl")

# ---------------- LOAD DATA ----------------


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not os.path.exists(DATA_PATH):
    st.error(
        "Churn_Modelling.csv file not found. Keep CSV in the same folder as app.py."
    )
    st.stop()

df = load_data()

# Remove unnecessary columns
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"], errors="ignore")

X = df.drop(columns=["Exited"])
y = df["Exited"]

# ---------------- TRAIN MODEL ----------------


@st.cache_resource
def train_model(X, y):

    categorical_features = ["Geography", "Gender"]

    numerical_features = [col for col in X.columns if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numerical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=45, stratify=y
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
    }

    return pipeline, X_test, y_test, y_pred, metrics


model, X_test, y_test, y_pred, metrics = train_model(X, y)

# Save trained pipeline
joblib.dump(model, MODEL_PATH)

# ---------------- SIDEBAR ----------------

st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "EDA",
        "Model Training",
        "Model Evaluation",
        "Prediction",
        "Bulk Prediction",
    ],
)

# ---------------- DASHBOARD ----------------

if menu == "Dashboard":
    st.header("📊 Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", df.shape[0])
    col2.metric("Total Features", X.shape[1])
    col3.metric("Churned Customers", int(y.sum()))
    col4.metric("Stayed Customers", int((y == 0).sum()))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Dataset Shape")
        st.write(df.shape)

    with col2:
        st.write("Missing Values")
        st.write(df.isnull().sum())

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ---------------- EDA ----------------

elif menu == "EDA":
    st.header("📈 Exploratory Data Analysis")

    st.subheader("1. Churn Distribution")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="Exited", ax=ax)
    ax.set_xticks([0, 1], ["Stayed", "Exited"])
    ax.set_title("Customer Churn Distribution")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("2. Geography Analysis")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="Geography", hue="Exited", ax=ax)
    ax.set_title("Churn by Geography")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("3. Gender Analysis")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="Gender", hue="Exited", ax=ax)
    ax.set_title("Churn by Gender")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("4. Age Distribution")

    fig, ax = plt.subplots()
    sns.histplot(data=df, x="Age", hue="Exited", kde=True, ax=ax)
    ax.set_title("Age Distribution by Churn")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("5. Balance Distribution")

    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="Exited", y="Balance", ax=ax)
    ax.set_xticks([0, 1], ["Stayed", "Exited"])
    ax.set_title("Balance vs Churn")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("6. Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm", ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

# ---------------- MODEL TRAINING ----------------

elif menu == "Model Training":
    st.header("🤖 Model Training")

    st.write("Algorithm: Logistic Regression")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Training Rows", len(X) - len(X_test))

    with col2:
        st.metric("Testing Rows", len(X_test))

    st.success("Logistic Regression model trained successfully!")

    st.write("Model Pipeline")
    st.code("""
1. OneHotEncoder
2. StandardScaler
3. LogisticRegression
    """)

    st.write("Saved Model Path:")
    st.code(MODEL_PATH)

# ---------------- MODEL EVALUATION ----------------

elif menu == "Model Evaluation":
    st.header("📊 Model Evaluation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")
    col2.metric("Precision", f"{metrics['Precision']:.4f}")
    col3.metric("Recall", f"{metrics['Recall']:.4f}")
    col4.metric("F1 Score", f"{metrics['F1 Score']:.4f}")

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stayed", "Exited"],
        yticklabels=["Stayed", "Exited"],
        ax=ax,
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Stayed", "Exited"],
        output_dict=True,
        zero_division=0,
    )

    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

# ---------------- SINGLE PREDICTION ----------------

elif menu == "Prediction":
    st.header("🔮 Customer Churn Prediction")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            credit_score = st.number_input("Credit Score", 300, 900, 650)

            geography = st.selectbox("Geography", df["Geography"].unique())

            gender = st.selectbox("Gender", df["Gender"].unique())

            age = st.number_input("Age", 18, 100, 35)

            tenure = st.number_input("Tenure", 0, 10, 5)

        with col2:
            balance = st.number_input("Balance", min_value=0.0, value=50000.0)

            products = st.number_input("Number of Products", 1, 4, 1)

            credit_card = st.selectbox("Has Credit Card", [0, 1])

            active_member = st.selectbox("Is Active Member", [0, 1])

            salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

        submit = st.form_submit_button("Predict Churn")

    if submit:
        input_data = pd.DataFrame(
            [
                {
                    "CreditScore": credit_score,
                    "Geography": geography,
                    "Gender": gender,
                    "Age": age,
                    "Tenure": tenure,
                    "Balance": balance,
                    "NumOfProducts": products,
                    "HasCrCard": credit_card,
                    "IsActiveMember": active_member,
                    "EstimatedSalary": salary,
                }
            ]
        )

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Customer is likely to EXIT.")
        else:
            st.success("Customer is likely to STAY.")

        st.metric("Churn Probability", f"{probability * 100:.2f}%")

# ---------------- BULK PREDICTION ----------------

elif menu == "Bulk Prediction":
    st.header("📂 Bulk Customer Prediction")

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:
        bulk_df = pd.read_csv(uploaded_file)

        required_columns = X.columns.tolist()

        missing_columns = [
            col for col in required_columns if col not in bulk_df.columns
        ]

        if missing_columns:
            st.error(f"Missing columns: {missing_columns}")

        else:
            predictions = model.predict(bulk_df[required_columns])

            probabilities = model.predict_proba(bulk_df[required_columns])[:, 1]

            result = bulk_df.copy()

            result["Predicted_Exited"] = predictions
            result["Churn_Probability"] = probabilities

            result["Churn_Status"] = result["Predicted_Exited"].map(
                {0: "Stayed", 1: "Exited"}
            )

            st.subheader("Prediction Results")
            st.dataframe(result, use_container_width=True)

            csv = result.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions CSV",
                data=csv,
                file_name="churn_predictions.csv",
                mime="text/csv",
            )

st.sidebar.success("App Ready")
