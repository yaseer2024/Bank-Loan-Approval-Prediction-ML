import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.preprocessing import preprocessor


# 1. Load dataset

ROOT_DIR = Path(__file__).resolve().parents[1]

data_path = ROOT_DIR / "data" / "raw" / "train.csv"

df = pd.read_csv(data_path)

print("Dataset loaded successfully!")


# 2. Separate features and target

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

print("\nDataset splitting completed!")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# 4. Define machine learning models

models = {

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

}


# 5. Train models

trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    print(f"{name} trained successfully!")


print("\nAll models trained successfully!")

print("Total models trained:", len(trained_models))