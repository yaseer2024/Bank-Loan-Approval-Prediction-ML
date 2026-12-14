import pandas as pd

from src.preprocessing import preprocessor

df = pd.read_csv("data/raw/train.csv")

X = df.drop(columns=["Loan_Status", "Loan_ID"])
y = df["Loan_Status"]

X_processed = preprocessor.fit_transform(X)

print("Original shape:", X.shape)
print("Processed shape:", X_processed.shape)

print("\nPreprocessing completed successfully!")