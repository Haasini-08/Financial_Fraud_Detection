
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
data = pd.read_csv("data/creditcard.csv")

print("Dataset loaded successfully!")
print(data.head())

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

print("Dataset shape:", data.shape)
print("\nClass distribution:")
print(y.value_counts())

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("scale", StandardScaler(), ["Time", "Amount"])
    ],
    remainder="passthrough"
)

# 5. Define algorithms
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

results = []
best_score = -1
best_model = None
best_name = ""

# 6. Train and compare
for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", algorithm)
    ])

    print(f"\nTraining {name}...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # 7. Evaluation
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    pr_auc = average_precision_score(
        y_test, probabilities
    )

    print("\nModel:", name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("PR-AUC:", pr_auc)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "PR-AUC": pr_auc
    })

    # Select model using PR-AUC
    if pr_auc > best_score:
        best_score = pr_auc
        best_model = pipeline
        best_name = name

# 8. Save comparison
os.makedirs("models", exist_ok=True)

results_df = pd.DataFrame(results)
results_df.to_csv("models/model_comparison.csv", index=False)

# 9. Save best model
joblib.dump({
    "model": best_model,
    "model_name": best_name,
    "threshold": 0.5,
    "feature_columns": list(X.columns)
}, "models/fraud_model.joblib")

print("\nBest Model:", best_name)
print("Best PR-AUC:", best_score)
print("Model saved successfully!")
