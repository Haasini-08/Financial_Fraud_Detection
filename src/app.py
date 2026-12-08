
import streamlit as st
import pandas as pd
import joblib

from src.database import (
    create_table,
    save_prediction,
    get_predictions,
    get_fraud_count
)

# Page configuration
st.set_page_config(
    page_title="AI Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():

    bundle = joblib.load("models/fraud_model.joblib")

    return bundle


bundle = load_model()

model = bundle["model"]
threshold = bundle["threshold"]
feature_columns = bundle["feature_columns"]
model_name = bundle["model_name"]

# Initialize SQL database
create_table()


# Application heading
st.title("🔍 Intelligent Financial Fraud Detection")

st.write(
    "Machine Learning Based Financial Transaction "
    "Fraud Detection Platform"
)

st.caption(f"Active ML Model: {model_name}")

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Fraud Prediction",
        "Prediction History"
    ]
)


# DASHBOARD
if page == "Dashboard":

    st.header("Project Dashboard")

    history = get_predictions()

    total = len(history)
    fraud = get_fraud_count()
    legitimate = total - fraud

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total)
    col2.metric("Fraud Detected", fraud)
    col3.metric("Legitimate", legitimate)

    if total > 0:

        st.subheader("Transaction Distribution")

        chart_data = pd.DataFrame({
            "Category": ["Fraud", "Legitimate"],
            "Count": [fraud, legitimate]
        })

        st.bar_chart(
            chart_data.set_index("Category")
        )

        st.subheader("Recent Predictions")

        st.dataframe(
            history.head(10),
            use_container_width=True
        )

    else:
        st.info("No predictions recorded yet.")


# FRAUD PREDICTION
elif page == "Fraud Prediction":

    st.header("Analyze Financial Transactions")

    st.write(
        "Upload a transaction CSV file to detect "
        "potentially fraudulent transactions."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")

        st.dataframe(data.head(10))

        if st.button("Run Fraud Detection"):

            actual_labels = None

            if "Class" in data.columns:
                actual_labels = data["Class"]

            # Remove target column if present
            features = data.drop(
                columns=["Class"],
                errors="ignore"
            )

            # Validate feature columns
            missing = [
                col for col in feature_columns
                if col not in features.columns
            ]

            if missing:

                st.error(
                    f"Missing required columns: {missing}"
                )

            else:

                # Match training feature order
                features = features[feature_columns]

                # Convert to numeric
                features = features.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if features.isnull().any().any():

                    st.error(
                        "Dataset contains missing or "
                        "non-numeric feature values."
                    )

                else:

                    # Generate probabilities
                    probabilities = model.predict_proba(
                        features
                    )[:, 1]

                    # Apply threshold
                    predictions = (
                        probabilities >= threshold
                    ).astype(int)

                    # Create result table
                    results = data.copy()

                    results["Fraud_Probability"] = probabilities
                    results["Prediction"] = predictions

                    results["Status"] = [
                        "Fraud" if value == 1
                        else "Legitimate"
                        for value in predictions
                    ]

                    # Save each prediction into SQL
                    for i, (_, row) in enumerate(
                        features.iterrows()
                    ):

                        amount = (
                            float(row["Amount"])
                            if "Amount" in row.index
                            else 0.0
                        )

                        actual = (
                            int(actual_labels.iloc[i])
                            if actual_labels is not None
                            else None
                        )

                        save_prediction(
                            amount=amount,
                            probability=float(probabilities[i]),
                            prediction=int(predictions[i]),
                            actual_class=actual,
                            features={
                                key: float(value)
                                for key, value in row.items()
                            }
                        )

                    # Display results
                    st.success(
                        "Fraud detection completed!"
                    )

                    fraud_count = int(
                        (predictions == 1).sum()
                    )

                    legitimate_count = int(
                        (predictions == 0).sum()
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Fraud Transactions",
                        fraud_count
                    )

                    col2.metric(
                        "Legitimate Transactions",
                        legitimate_count
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Prediction Report",
                        data=results.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="fraud_report.csv",
                        mime="text/csv"
                    )


# PREDICTION HISTORY
elif page == "Prediction History":

    st.header("SQL Prediction History")

    history = get_predictions()

    if not history.empty:

        st.dataframe(
            history,
            use_container_width=True
        )

        st.download_button(
            "Download History",
            data=history.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

    else:

        st.info("No transaction history available.")
