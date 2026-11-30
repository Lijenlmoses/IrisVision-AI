import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_DIR / "iris_dataset.csv")

print("=" * 60)
print("IRISVISION AI - DATA PREPROCESSING")
print("=" * 60)

# 1. Check missing values
print("\nMissing values:", df.isnull().sum().sum())

if df.isnull().any().any():
    raise ValueError("Dataset contains missing values.")

# 2. Remove duplicate records
print("\nOriginal dataset shape:", df.shape)

duplicates = int(df.duplicated().sum())

df = df.drop_duplicates().reset_index(drop=True)

print("Duplicates removed:", duplicates)
print("Cleaned dataset shape:", df.shape)

# 3. Define input features
features = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

X = df[features]
y = df["target"]

# 4. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# 5. Display class distributions
print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

# 6. Save cleaned dataset
df.to_csv(
    DATA_DIR / "iris_cleaned.csv",
    index=False
)

# 7. Save training and testing data
processed_data = {
    "X_train": X_train,
    "X_test": X_test,
    "y_train": y_train,
    "y_test": y_test,
    "feature_names": features,
    "target_names": [
        "setosa",
        "versicolor",
        "virginica"
    ]
}

joblib.dump(
    processed_data,
    DATA_DIR / "processed_data.pkl"
)

# 8. Save preprocessing summary
summary = {
    "original_samples": len(df) + duplicates,
    "duplicates_removed": duplicates,
    "cleaned_samples": len(df),
    "missing_values": int(df.isnull().sum().sum()),
    "number_of_features": len(features),
    "number_of_classes": int(y.nunique()),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "test_size": 0.20,
    "random_state": 42,
    "stratified_split": True
}

with open(
    RESULTS_DIR / "preprocessing_summary.json",
    "w"
) as file:
    json.dump(summary, file, indent=4)

print("\nPreprocessing Summary:")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nData preprocessing completed successfully!")
print("The dataset is ready for model training.")
