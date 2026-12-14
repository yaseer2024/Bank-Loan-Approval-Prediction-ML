import pandas as pd
import joblib

from pathlib import Path


# 1. Project paths

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "best_loan_model.joblib"

TEST_PATH = ROOT_DIR / "data" / "raw" / "test.csv"

OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "loan_predictions.csv"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


# 2. Load saved model

model = joblib.load(MODEL_PATH)

print("Saved model loaded successfully!")


# 3. Load new dataset

test_df = pd.read_csv(TEST_PATH)

print("Test dataset loaded successfully!")

print("Test dataset shape:", test_df.shape)


# 4. Preserve Loan_ID

loan_ids = test_df["Loan_ID"]


# 5. Remove identifier

X_new = test_df.drop(columns=["Loan_ID"])


# 6. Generate predictions

predictions = model.predict(X_new)


# 7. Create prediction dataframe

prediction_df = pd.DataFrame({
    "Loan_ID": loan_ids,
    "Loan_Status": predictions
})


# 8. Export predictions

prediction_df.to_csv(OUTPUT_PATH, index=False)

print("\nPredictions generated successfully!")

print("\nPrediction summary:")

print(prediction_df["Loan_Status"].value_counts())

print("\nFirst five predictions:")

print(prediction_df.head())

print("\nPrediction file saved at:", OUTPUT_PATH)