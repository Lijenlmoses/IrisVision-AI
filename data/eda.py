import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "iris_dataset.csv"
RESULTS_DIR = BASE_DIR / "results" / "eda"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

features = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

# Graph styling
sns.set_theme(style="whitegrid", palette="Set2")

print("=" * 60)
print("IRISVISION AI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Generated: {filename}")


# 1. Class Distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="species",
    hue="species",
    legend=False
)

plt.title("Iris Species Distribution")
plt.xlabel("Flower Species")
plt.ylabel("Number of Samples")

save_plot("01_class_distribution.png")


# 2. Feature Histograms
df[features].hist(
    figsize=(12, 8),
    bins=20,
    edgecolor="black",
    color="steelblue"
)

plt.suptitle("Distribution of Iris Features")

save_plot("02_feature_histograms.png")


# 3. Correlation Heatmap
plt.figure(figsize=(9, 7))

sns.heatmap(
    df[features].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    square=True
)

plt.title("Feature Correlation Heatmap")

save_plot("03_correlation_heatmap.png")


# 4. Pair Plot
pair_plot = sns.pairplot(
    df,
    vars=features,
    hue="species",
    diag_kind="hist"
)

pair_plot.fig.suptitle(
    "Iris Feature Relationships",
    y=1.02
)

pair_plot.savefig(
    RESULTS_DIR / "04_pairplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(pair_plot.fig)
print("Generated: 04_pairplot.png")


# 5. Box Plots
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for feature, ax in zip(features, axes.flatten()):

    sns.boxplot(
        data=df,
        x="species",
        y=feature,
        hue="species",
        legend=False,
        ax=ax
    )

    ax.set_title(feature.title())
    ax.set_xlabel("Species")

fig.suptitle("Feature Distribution by Species")

save_plot("05_boxplots.png")


# 6. Petal Scatter Plot
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="species",
    style="species",
    s=85
)

plt.title("Petal Length vs Petal Width")

save_plot("06_petal_scatter.png")


# 7. Sepal Scatter Plot
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="sepal length (cm)",
    y="sepal width (cm)",
    hue="species",
    style="species",
    s=85
)

plt.title("Sepal Length vs Sepal Width")

save_plot("07_sepal_scatter.png")


# 8. Violin Plots
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for feature, ax in zip(features, axes.flatten()):

    sns.violinplot(
        data=df,
        x="species",
        y=feature,
        hue="species",
        legend=False,
        ax=ax
    )

    ax.set_title(feature.title())

fig.suptitle("Feature Density by Species")

save_plot("08_violin_plots.png")


# Save statistical summaries
df[features].describe().to_csv(
    RESULTS_DIR / "statistical_summary.csv"
)

df[features].corr().to_csv(
    RESULTS_DIR / "correlation_matrix.csv"
)

df.groupby("species")[features].mean().to_csv(
    RESULTS_DIR / "species_feature_means.csv"
)

print("\nStatistical Summary:")
print(df[features].describe())

print("\nCorrelation Matrix:")
print(df[features].corr())

print("\nEDA completed successfully!")
print(f"Results saved in: {RESULTS_DIR}")
