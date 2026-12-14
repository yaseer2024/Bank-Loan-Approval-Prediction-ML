import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from src.preprocessing import preprocessor


# 1. Project paths

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "train.csv"

MODEL_PATH = ROOT_DIR / "models" / "best_loan_model.joblib"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# 2. Load dataset

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")


# 3. Separate features and target

X = df.drop(columns=["Loan_Status", "Loan_ID"])

y = df["Loan_Status"]


# 4. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. Create Logistic Regression pipeline

best_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])


# 6. Train selected model

print("\nTraining the selected model...")

best_model.fit(X_train, y_train)

print("Logistic Regression trained successfully!")


# 7. Save complete pipeline

joblib.dump(best_model, MODEL_PATH)

print("\nModel saved successfully!")

print("Saved location:", MODEL_PATH)
