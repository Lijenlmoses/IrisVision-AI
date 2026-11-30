import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import sys
from pathlib import Path

# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
EDA_DIR = RESULTS_DIR / "eda"
EVAL_DIR = RESULTS_DIR / "evaluation"

# Make project services importable from the Streamlit entry point.
sys.path.insert(0, str(BASE_DIR))
from services.database import (
    initialize_database, save_prediction, get_history,
    delete_prediction, clear_history
)

st.set_page_config(
    page_title="IrisVision AI",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

try:
    initialize_database()
except Exception as error:
    st.error(f"Database initialization failed: {error}")
    st.stop()

# Application styling
st.markdown("""
<style>
.stApp {
    background-color: #f0f7f3;
    color: #14532d;
}

[data-testid="stSidebar"] {
    background-color: #e2efe5;
}

[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 20px;
    border: 1px solid #bbdbc4;
    border-radius: 14px;
}

.hero {
    background: linear-gradient(
        120deg, #14532d, #15803d
    );
    color: white;
    padding: 40px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    color: #dcfce7;
    font-size: 18px;
}

.stButton > button {
    background-color: #15803d;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #166534;
    color: white;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(
        MODELS_DIR / "best_model.pkl"
    )


@st.cache_data
def load_dataset():
    return pd.read_csv(
        DATA_DIR / "iris_dataset.csv"
    )


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


metadata = load_json(
    RESULTS_DIR / "model_metadata.json"
)

metrics = load_json(
    EVAL_DIR / "best_model_metrics.json"
)

preprocessing = load_json(
    RESULTS_DIR / "preprocessing_summary.json"
)

df = load_dataset()

species_names = [
    "Iris Setosa",
    "Iris Versicolor",
    "Iris Virginica"
]

species_information = {
    "Iris Setosa": (
        "Usually has relatively short petals "
        "and narrow petal widths."
    ),
    "Iris Versicolor": (
        "Generally has intermediate petal "
        "length and width measurements."
    ),
    "Iris Virginica": (
        "Generally has larger petal measurements "
        "than the other two species."
    )
}


def show_graph(path, caption):
    if path.is_file():
        st.image(
            str(path),
            caption=caption,
            width="stretch"
        )

        st.download_button(
            f"Download {caption}",
            data=path.read_bytes(),
            file_name=path.name,
            mime="image/png",
            key=str(path)
        )
    else:
        st.warning(f"File not found: {path.name}")


# Sidebar navigation
with st.sidebar:

    st.title("🌸 IrisVision AI")

    st.caption(
        "Intelligent Flower Classification"
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Flower Prediction",
            "Prediction History",
            "Dataset Explorer",
            "Exploratory Data Analysis",
            "Model Performance",
            "About System"
        ]
    )

    st.divider()

    if (MODELS_DIR / "best_model.pkl").is_file():
        st.success("Trained model available")
    else:
        st.error("Model not found")

    st.caption("IrisVision AI | Version 1.1")


# DASHBOARD
if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🌸 IrisVision AI</h1>
        <h3>Intelligent Flower Classification</h3>
        <p>
        An artificial intelligence system
        for predicting Iris flower species
        using machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset Samples",
        preprocessing["original_samples"]
    )

    c2.metric(
        "Test Accuracy",
        f'{metrics["Accuracy"]:.2%}'
    )

    c3.metric(
        "Models Trained",
        6
    )

    c4.metric(
        "Flower Species",
        3
    )

    st.subheader("Selected Machine Learning Model")

    st.success(metadata["best_model"])

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Precision",
        f'{metrics["Precision"]:.2%}'
    )

    c2.metric(
        "Recall",
        f'{metrics["Recall"]:.2%}'
    )

    c3.metric(
        "F1 Score",
        f'{metrics["F1 Score"]:.2%}'
    )

    st.subheader("Dataset Distribution")

    distribution = df["species"].value_counts()

    st.bar_chart(distribution)

    st.subheader("System Information")

    st.table({
        "Parameter": [
            "Dataset Source",
            "Original Samples",
            "Cleaned Samples",
            "Training Samples",
            "Testing Samples",
            "Input Features",
            "Target Classes",
            "Selected Model"
        ],
        "Value": [
            "Scikit-learn Iris Dataset",
            str(preprocessing["original_samples"]),
            str(preprocessing["cleaned_samples"]),
            str(preprocessing["training_samples"]),
            str(preprocessing["testing_samples"]),
            "4",
            "3",
            metadata["best_model"]
        ]
    })


# FLOWER PREDICTION
elif page == "Flower Prediction":

    st.title("🌸 Predict Flower Species")

    st.write(
        "Enter the four flower measurements "
        "in centimetres."
    )

    features = metadata["feature_names"]

    c1, c2 = st.columns(2)

    with c1:

        sepal_length = st.slider(
            "Sepal Length (cm)",
            4.0, 8.0, 5.1, 0.1
        )

        sepal_width = st.slider(
            "Sepal Width (cm)",
            2.0, 4.5, 3.5, 0.1
        )

    with c2:

        petal_length = st.slider(
            "Petal Length (cm)",
            1.0, 7.0, 1.4, 0.1
        )

        petal_width = st.slider(
            "Petal Width (cm)",
            0.1, 2.5, 0.2, 0.1
        )

    values = [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]

    input_data = pd.DataFrame(
        [values],
        columns=features
    )

    if st.button(
        "🔍 Predict Flower Species",
        width="stretch"
    ):

        try:

            model = load_model()

            prediction = int(
                model.predict(input_data)[0]
            )

            probabilities = (
                model.predict_proba(input_data)[0]
            )

            predicted_species = (
                species_names[prediction]
            )

            probability_map = {
                int(cls): float(prob)
                for cls, prob in zip(
                    model.classes_,
                    probabilities
                )
            }

            confidence = probability_map[
                prediction
            ]

            st.session_state["iris_prediction"] = {
                "species": predicted_species,
                "confidence": confidence,
                "probabilities": probability_map,
                "measurements": values
            }

            # Save only when a prediction is explicitly requested.
            try:
                save_prediction(
                    sepal_length, sepal_width,
                    petal_length, petal_width,
                    predicted_species, confidence,
                    metadata["best_model"]
                )
                st.toast("Prediction saved to history.")
            except Exception as db_error:
                st.warning(f"Prediction succeeded but could not be saved: {db_error}")

        except Exception as error:

            st.session_state.pop(
                "iris_prediction", None
            )

            st.error(f"Prediction failed: {error}")

    result = st.session_state.get(
        "iris_prediction"
    )

    if (
        result
        and result["measurements"] == values
    ):

        st.divider()

        st.success(
            f'Predicted Species: {result["species"]}'
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Predicted Species",
            result["species"]
        )

        c2.metric(
            "Model Probability",
            f'{result["confidence"]:.2%}'
        )

        st.info(
            species_information[result["species"]]
        )

        st.subheader("Class Probabilities")

        for index, name in enumerate(species_names):

            probability = result[
                "probabilities"
            ].get(index, 0.0)

            st.write(
                f"{name}: {probability:.2%}"
            )

            st.progress(probability)

        probability_df = pd.DataFrame({
            "Species": species_names,
            "Probability": [
                result["probabilities"].get(i, 0)
                for i in range(3)
            ]
        })

        st.bar_chart(
            probability_df.set_index("Species")
        )

        st.caption(
            "Model probabilities are not guarantees "
            "that a classification is correct."
        )

        report = {
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width,
            "predicted_species": result["species"],
            "model_probability": result["confidence"]
        }

        st.download_button(
            "Download Prediction Result",
            data=pd.DataFrame(
                [report]
            ).to_csv(index=False),
            file_name="iris_prediction.csv",
            mime="text/csv",
            width="stretch"
        )


# PREDICTION HISTORY
elif page == "Prediction History":

    st.title("📋 Prediction History")
    st.caption("Review saved classifications and export prediction reports.")
    st.info("History is stored in the local SQLite database. Records are shared by users of this app instance; cloud storage may reset.")

    try:
        history = pd.DataFrame(get_history())
    except Exception as error:
        st.error(f"Could not load prediction history: {error}")
        st.stop()

    if history.empty:
        st.metric("Total Predictions", 0)
        st.info("No predictions saved yet. Open Flower Prediction to get started.")
    else:
        counts = history["predicted_species"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Predictions", len(history))
        c2.metric("Average Probability", f'{history["confidence"].mean():.2%}')
        c3.metric("Most Predicted Species", counts.index[0])
        c4.metric("Species Classified", history["predicted_species"].nunique())

        st.subheader("Prediction Distribution")
        st.bar_chart(counts.reindex(species_names, fill_value=0))
        st.subheader("Prediction Activity")
        dates = pd.to_datetime(history["created_at"], errors="coerce")
        daily = dates.dropna().dt.date.value_counts().sort_index()
        if not daily.empty:
            st.line_chart(daily)

        st.subheader("Search and Filter Records")
        c1, c2 = st.columns(2)
        selected = c1.multiselect("Filter Species", species_names, default=species_names)
        query = c2.text_input("Search by ID, species, model or date").strip()
        filtered = history[history["predicted_species"].isin(selected)].copy()
        if query:
            searchable = filtered[["id", "predicted_species", "model_name", "created_at"]].astype(str)
            mask = searchable.apply(lambda col: col.str.contains(query, case=False, regex=False)).any(axis=1)
            filtered = filtered[mask]

        st.caption(f"Showing {len(filtered)} of {len(history)} records")
        display = filtered.copy()
        display["confidence"] = display["confidence"].map(lambda value: f"{value:.2%}")
        st.dataframe(display, hide_index=True, width="stretch")
        st.download_button(
            "Download Filtered Prediction Report",
            data=filtered.to_csv(index=False),
            file_name="irisvision_prediction_history.csv",
            mime="text/csv",
            disabled=filtered.empty
        )

        with st.expander("Manage Prediction Records"):
            st.warning("Deletion is permanent. Use these controls only in a trusted local environment.")
            # Destructive controls are disabled by default on public deployments.
            import os
            if os.environ.get("IRISVISION_ALLOW_DELETE") == "1":
                record_id = st.selectbox(
                    "Select record to delete", history["id"].astype(int).tolist()
                )
                confirm_one = st.checkbox("Confirm deletion of selected record")
                if st.button("Delete Selected Record", disabled=not confirm_one):
                    try:
                        delete_prediction(int(record_id))
                        st.rerun()
                    except Exception as error:
                        st.error(f"Deletion failed: {error}")
                st.divider()
                confirm_all = st.checkbox("I understand all prediction records will be deleted")
                if st.button("Clear All History", disabled=not confirm_all):
                    try:
                        clear_history()
                        st.rerun()
                    except Exception as error:
                        st.error(f"Could not clear history: {error}")
            else:
                st.caption("Deletion controls are disabled. Enable them only for trusted local use.")


# DATASET EXPLORER
elif page == "Dataset Explorer":

    st.title("📁 Dataset Explorer")

    c1, c2, c3 = st.columns(3)

    c1.metric("Samples", len(df))
    c2.metric("Input Features", 4)
    c3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    selected_species = st.multiselect(
        "Filter Species",
        options=sorted(
            df["species"].unique()
        ),
        default=sorted(
            df["species"].unique()
        )
    )

    filtered = df[
        df["species"].isin(selected_species)
    ]

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Dataset",
        data=filtered.to_csv(index=False),
        file_name="iris_dataset.csv",
        mime="text/csv"
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df[metadata["feature_names"]].describe(),
        width="stretch"
    )

    st.subheader("Species Distribution")

    st.bar_chart(
        filtered["species"].value_counts()
    )


# EXPLORATORY DATA ANALYSIS
elif page == "Exploratory Data Analysis":

    st.title("📊 Exploratory Data Analysis")

    graphs = {
        "Class Distribution":
            "01_class_distribution.png",

        "Feature Histograms":
            "02_feature_histograms.png",

        "Correlation Heatmap":
            "03_correlation_heatmap.png",

        "Feature Relationships":
            "04_pairplot.png",

        "Feature Box Plots":
            "05_boxplots.png",

        "Petal Measurements":
            "06_petal_scatter.png",

        "Sepal Measurements":
            "07_sepal_scatter.png",

        "Feature Density":
            "08_violin_plots.png"
    }

    selected_graph = st.selectbox(
        "Select Visualization",
        list(graphs.keys())
    )

    show_graph(
        EDA_DIR / graphs[selected_graph],
        selected_graph
    )

    st.subheader("Key Dataset Observations")

    st.write("""
    - The original dataset contains three
      equally represented species.
    - Petal length and width provide useful
      information for species classification.
    - Setosa is relatively distinct from
      the other two species.
    - Versicolor and Virginica have some
      overlapping measurements.
    """)


# MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("📈 Model Performance Analytics")

    st.success(
        f'Selected Model: {metadata["best_model"]}'
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f'{metrics["Accuracy"]:.2%}'
    )

    c2.metric(
        "Precision",
        f'{metrics["Precision"]:.2%}'
    )

    c3.metric(
        "Recall",
        f'{metrics["Recall"]:.2%}'
    )

    c4.metric(
        "F1 Score",
        f'{metrics["F1 Score"]:.2%}'
    )

    tabs = st.tabs([
        "Model Comparison",
        "Confusion Matrix",
        "ROC Curves",
        "Probability Metrics",
        "Classification Report",
        "Test Predictions"
    ])

    with tabs[0]:

        st.subheader(
            "Cross-Validation Results"
        )

        cv = pd.read_csv(
            RESULTS_DIR / "model_comparison.csv"
        )

        st.dataframe(
            cv,
            width="stretch",
            hide_index=True
        )

        st.subheader(
            "Independent Test Results"
        )

        comparison = pd.read_csv(
            EVAL_DIR / "evaluation_comparison.csv"
        )

        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True
        )

        show_graph(
            EVAL_DIR /
            "model_performance_comparison.png",
            "Model Performance Comparison"
        )

    with tabs[1]:

        show_graph(
            EVAL_DIR /
            "best_model_confusion_matrix.png",
            "Best Model Confusion Matrix"
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Correct Predictions",
            metrics["Correct Predictions"]
        )

        c2.metric(
            "Incorrect Predictions",
            metrics["Incorrect Predictions"]
        )

    with tabs[2]:

        st.metric(
            "Macro ROC AUC",
            f'{metrics["ROC AUC"]:.4f}'
        )

        show_graph(
            EVAL_DIR /
            "best_model_roc_curve.png",
            "Multiclass ROC Curves"
        )

        show_graph(
            EVAL_DIR / "auc_comparison.png",
            "AUC Comparison"
        )

    with tabs[3]:

        c1, c2 = st.columns(2)

        c1.metric(
            "Log Loss",
            f'{metrics["Log Loss"]:.4f}'
        )

        c2.metric(
            "Brier Score",
            f'{metrics["Brier Score"]:.4f}'
        )

        show_graph(
            EVAL_DIR / "probability_metrics.png",
            "Probability Error Comparison"
        )

        st.caption(
            "Lower log loss and Brier scores "
            "indicate better probability predictions."
        )

    with tabs[4]:

        prefix = (
            metadata["best_model"]
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        report = pd.read_csv(
            EVAL_DIR / f"{prefix}_report.csv"
        )

        st.dataframe(
            report,
            width="stretch"
        )

    with tabs[5]:

        predictions = pd.read_csv(
            EVAL_DIR / "test_predictions.csv"
        )

        st.dataframe(
            predictions,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Test Predictions",
            data=predictions.to_csv(index=False),
            file_name="test_predictions.csv",
            mime="text/csv"
        )

    st.warning(
        "The independent test dataset contains "
        "only 30 samples. Results should be "
        "interpreted with this limitation."
    )


# ABOUT SYSTEM
elif page == "About System":

    st.title("About IrisVision AI")

    st.write("""
    IrisVision AI is a machine learning
    application developed to classify Iris
    flowers into three species based on
    four physical measurements.

    The system compares six classification
    algorithms and selects the best model
    using five-fold cross-validation.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Scikit-learn
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Streamlit
    - Joblib
    """)

    st.subheader("Supported Flower Species")

    for name, description in species_information.items():

        st.markdown(f"**{name}**")
        st.write(description)

    st.subheader("Project Purpose")

    st.write(
        "An academic machine learning project "
        "demonstrating multiclass classification, "
        "model evaluation and web application "
        "deployment."
    )


st.divider()

st.caption(
    "© 2026 IrisVision AI | "
    "Machine Learning and Artificial Intelligence"
)
