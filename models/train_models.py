import pandas as pd
import numpy as np
import joblib
import json
import time
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    cross_validate,
    StratifiedKFold
)

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Load preprocessed dataset
data = joblib.load(
    DATA_DIR / "processed_data.pkl"
)

X_train = data["X_train"]
y_train = data["y_train"]

print("=" * 65)
print("IRISVISION AI - MACHINE LEARNING MODEL TRAINING")
print("=" * 65)

print("\nTraining samples:", len(X_train))
print("Number of features:", X_train.shape[1])

# Define machine learning models
models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "K-Nearest Neighbours": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier(
            n_neighbors=5
        ))
    ]),

    "Support Vector Machine": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        ))
    ]),

    "Gaussian Naive Bayes": GaussianNB()
}

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision_macro",
    "recall": "recall_macro",
    "f1": "f1_macro"
}

results = []
trained_models = {}

# Train and evaluate each model
for name, model in models.items():

    print("\n" + "-" * 65)
    print(f"Training: {name}")
    print("-" * 65)

    # Cross-validation
    start = time.perf_counter()

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        error_score="raise"
    )

    cv_time = time.perf_counter() - start

    # Train on the complete training set
    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    # Record performance
    result = {
        "Model": name,

        "CV Accuracy": float(
            np.mean(scores["test_accuracy"])
        ),

        "CV Accuracy Std": float(
            np.std(scores["test_accuracy"])
        ),

        "CV Precision": float(
            np.mean(scores["test_precision"])
        ),

        "CV Recall": float(
            np.mean(scores["test_recall"])
        ),

        "CV F1 Score": float(
            np.mean(scores["test_f1"])
        ),

        "CV Time": cv_time,

        "Training Time": training_time
    }

    results.append(result)
    trained_models[name] = model

    # Save individual model
    filename = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + ".pkl"
    )

    joblib.dump(
        model,
        MODELS_DIR / filename
    )

    print(
        f"CV Accuracy: "
        f'{result["CV Accuracy"]:.2%}'
    )

    print(
        f"CV Precision: "
        f'{result["CV Precision"]:.2%}'
    )

    print(
        f"CV Recall: "
        f'{result["CV Recall"]:.2%}'
    )

    print(
        f"CV F1 Score: "
        f'{result["CV F1 Score"]:.2%}'
    )

    print(
        f"Training Time: "
        f"{training_time:.4f} seconds"
    )

# Create model comparison table
comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by=["CV F1 Score", "CV Accuracy"],
    ascending=False,
    kind="stable"
).reset_index(drop=True)

# Save comparison results
comparison.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

# Select best model using cross-validation
best_model_name = comparison.iloc[0]["Model"]

best_model = trained_models[best_model_name]

# Save best model
joblib.dump(
    best_model,
    MODELS_DIR / "best_model.pkl"
)

# Save model information
metadata = {
    "best_model": best_model_name,

    "selection_metric": "CV F1 Score",

    "cv_accuracy": float(
        comparison.iloc[0]["CV Accuracy"]
    ),

    "cv_precision": float(
        comparison.iloc[0]["CV Precision"]
    ),

    "cv_recall": float(
        comparison.iloc[0]["CV Recall"]
    ),

    "cv_f1_score": float(
        comparison.iloc[0]["CV F1 Score"]
    ),

    "cross_validation_folds": 5,

    "training_samples": len(X_train),

    "feature_names": data["feature_names"],

    "target_names": data["target_names"],

    "random_state": 42
}

with open(
    RESULTS_DIR / "model_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

# Display final results
print("\n" + "=" * 65)
print("MODEL COMPARISON RESULTS")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nBest Model:", best_model_name)

print(
    "Best CV Accuracy:",
    f'{metadata["cv_accuracy"]:.2%}'
)

print(
    "Best CV F1 Score:",
    f'{metadata["cv_f1_score"]:.2%}'
)

print("\nBest model saved as best_model.pkl")

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
