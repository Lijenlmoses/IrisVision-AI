import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import time

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    auc,
    log_loss
)

from sklearn.preprocessing import label_binarize

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
EVAL_DIR = RESULTS_DIR / "evaluation"

EVAL_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# Load preprocessed dataset
data = joblib.load(
    DATA_DIR / "processed_data.pkl"
)

X_test = data["X_test"]
y_test = data["y_test"]

class_names = data["target_names"]
classes = np.arange(len(class_names))

y_binary = label_binarize(
    y_test,
    classes=classes
)

# Load model metadata
with open(
    RESULTS_DIR / "model_metadata.json",
    encoding="utf-8"
) as file:
    metadata = json.load(file)

best_model_name = metadata["best_model"]

# Model files
model_files = {
    "Logistic Regression":
        "logistic_regression.pkl",

    "Decision Tree":
        "decision_tree.pkl",

    "Random Forest":
        "random_forest.pkl",

    "K-Nearest Neighbours":
        "k_nearest_neighbours.pkl",

    "Support Vector Machine":
        "support_vector_machine.pkl",

    "Gaussian Naive Bayes":
        "gaussian_naive_bayes.pkl"
}

evaluation_results = []

print("=" * 65)
print("IRISVISION AI - ADVANCED MODEL EVALUATION")
print("=" * 65)

print("Testing samples:", len(X_test))
print("Selected model:", best_model_name)


def save_plot(filename):

    plt.tight_layout()

    plt.savefig(
        EVAL_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Generated: {filename}")


# Evaluate all six models
for name, filename in model_files.items():

    print("\n" + "-" * 65)
    print(f"Evaluating: {name}")
    print("-" * 65)

    model = joblib.load(
        MODELS_DIR / filename
    )

    # Generate predictions
    start = time.perf_counter()

    y_pred = model.predict(X_test)

    inference_time = time.perf_counter() - start

    probabilities = model.predict_proba(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(
        y_test, y_pred
    )

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities,
        multi_class="ovr",
        average="macro",
        labels=classes
    )

    loss = log_loss(
        y_test,
        probabilities,
        labels=classes
    )

    # Multiclass Brier score
    brier = np.mean(
        np.sum(
            (probabilities - y_binary) ** 2,
            axis=1
        )
    )

    result = {
        "Model": name,
        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1 Score": float(f1),
        "ROC AUC": float(auc_score),
        "Log Loss": float(loss),
        "Brier Score": float(brier),
        "Inference Time (s)": inference_time
    }

    evaluation_results.append(result)

    # Create safe filename
    prefix = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=classes,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        EVAL_DIR / f"{prefix}_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=classes
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Species")
    plt.ylabel("Actual Species")

    save_plot(
        f"{prefix}_confusion_matrix.png"
    )

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1 Score: {f1:.2%}")
    print(f"ROC AUC: {auc_score:.4f}")
    print(f"Log Loss: {loss:.4f}")
    print(f"Brier Score: {brier:.4f}")


# Save evaluation comparison
comparison = pd.DataFrame(
    evaluation_results
)

comparison.to_csv(
    EVAL_DIR / "evaluation_comparison.csv",
    index=False
)

# Compare classification performance
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

ax = comparison.set_index(
    "Model"
)[metrics].plot(
    kind="bar",
    figsize=(14, 7)
)

ax.set_title("Machine Learning Model Comparison")
ax.set_ylabel("Performance Score")
ax.set_ylim(0, 1.08)

plt.xticks(rotation=25, ha="right")
plt.legend(loc="lower right")

save_plot("model_performance_comparison.png")


# Compare ROC AUC
plt.figure(figsize=(11, 6))

sns.barplot(
    data=comparison,
    x="ROC AUC",
    y="Model",
    color="steelblue"
)

plt.title("Multiclass ROC AUC Comparison")
plt.xlim(0, 1.05)

save_plot("auc_comparison.png")


# Probability metric comparison
comparison.set_index("Model")[
    ["Log Loss", "Brier Score"]
].plot(
    kind="bar",
    figsize=(13, 6)
)

plt.title("Probability Error Comparison")
plt.ylabel("Error - Lower Is Better")
plt.xticks(rotation=25, ha="right")

save_plot("probability_metrics.png")


# Evaluate the selected best model
best_model = joblib.load(
    MODELS_DIR / "best_model.pkl"
)

best_predictions = best_model.predict(
    X_test
)

best_probabilities = best_model.predict_proba(
    X_test
)

# Best model confusion matrix
best_cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=classes
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    best_cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(
    f"Best Model - {best_model_name}"
)

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")

save_plot("best_model_confusion_matrix.png")


# ROC curves for the selected model
plt.figure(figsize=(9, 7))

for index, species in enumerate(class_names):

    fpr, tpr, thresholds = roc_curve(
        y_binary[:, index],
        best_probabilities[:, index]
    )

    class_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{species} (AUC = {class_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Best Model - Multiclass ROC Curves")
plt.legend(loc="lower right")

save_plot("best_model_roc_curve.png")


# Save prediction results
prediction_df = X_test.copy()

prediction_df["Actual"] = [
    class_names[int(i)]
    for i in y_test
]

prediction_df["Predicted"] = [
    class_names[int(i)]
    for i in best_predictions
]

prediction_df["Correct"] = (
    np.asarray(y_test) == best_predictions
)

for index, species in enumerate(class_names):

    prediction_df[
        f"Probability_{species}"
    ] = best_probabilities[:, index]

prediction_df.to_csv(
    EVAL_DIR / "test_predictions.csv",
    index=False
)


# Save final evaluation summary
best_result = comparison[
    comparison["Model"] == best_model_name
].iloc[0].to_dict()

best_result["Test Samples"] = len(X_test)

best_result["Correct Predictions"] = int(
    np.sum(
        np.asarray(y_test) == best_predictions
    )
)

best_result["Incorrect Predictions"] = int(
    np.sum(
        np.asarray(y_test) != best_predictions
    )
)

with open(
    EVAL_DIR / "best_model_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        best_result,
        file,
        indent=4
    )

print("\n" + "=" * 65)
print("FINAL MODEL EVALUATION")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nSELECTED BEST MODEL:")
print(best_model_name)

for key, value in best_result.items():
    print(f"{key}: {value}")

print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")
print(f"Results saved in: {EVAL_DIR}")
