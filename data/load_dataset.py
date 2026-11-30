import pandas as pd
from sklearn.datasets import load_iris
from pathlib import Path

# Load the original Iris dataset
iris = load_iris()

# Create a DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add target and species columns
df["target"] = iris.target

df["species"] = df["target"].map(
    dict(enumerate(iris.target_names))
)

# Dataset overview
print("=" * 60)
print("IRISVISION AI - DATASET INSPECTION")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nClass Distribution:")
print(df["species"].value_counts())

# Save dataset as CSV
output_path = Path(__file__).resolve().parent / "iris_dataset.csv"

df.to_csv(output_path, index=False)

print("\nDataset saved successfully!")
print(output_path)
