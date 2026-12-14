import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.preprocessing import preprocessor


# 1. Project paths

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "train.csv"

FIGURE_PATH = ROOT_DIR / "reports" / "figures"

FIGURE_PATH.mkdir(parents=True, exist_ok=True)


# 2. Load dataset

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Loan_Status", "Loan_ID"])

y = df["Loan_Status"]


# 3. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. Define models

models = {

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

}


# 5. Train and evaluate models

results = {}

trained_models = {}

for name, model in models.items():

    print(f"\n{'=' * 50}")
    print(f"Evaluating: {name}")
    print('=' * 50)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)

    # Probability of loan approval
    y_prob = pipeline.predict_proba(X_test)

    approval_index = list(pipeline.classes_).index("Y")

    approval_prob = y_prob[:, approval_index]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label="Y", zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, pos_label="Y", zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, pos_label="Y", zero_division=0
    )

    roc_auc = roc_auc_score(
        (y_test == "Y").astype(int),
        approval_prob
    )

    # Store results
    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    }

    trained_models[name] = pipeline

    # Print metrics
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["Y", "N"]
    )

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Approved", "Rejected"],
        yticklabels=["Approved", "Rejected"]
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        FIGURE_PATH / f"{filename}_confusion_matrix.png"
    )

    plt.close()


# 6. Compare all models

results_df = pd.DataFrame(results).T

print("\n\n========== MODEL COMPARISON ==========")

print(results_df.round(4))


# 7. Identify best model using ROC-AUC

best_model_name = results_df["ROC-AUC"].idxmax()

print("\nBest Model based on ROC-AUC:", best_model_name)

print("\nEvaluation completed successfully!")

print("Confusion matrix images saved in:", FIGURE_PATH)