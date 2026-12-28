# pages/Model.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import lightgbm as lgb
import sys
from pathlib import Path
import joblib
from io import BytesIO

# Path fix
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import init_session_state, is_data_loaded
from utils.sidebar import show_sidebar

# Page config
st.set_page_config(
    page_title="Model Training",
    page_icon="",
    layout="wide"
)

# Init + Sidebar
init_session_state()
show_sidebar()

st.title(" Model Training")
st.markdown("**LightGBM + Optional Optuna Tuning**")

# Check data
if not is_data_loaded():
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

df = st.session_state.df.copy()

# Status
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Dataset", st.session_state.get("filename", "—"))
with col2:
    st.metric("Shape", f"{df.shape[0]:,} × {df.shape[1]}")
with col3:
    st.metric("Cleaned", "Yes" if st.session_state.get("cleaned", False) else "No")

st.markdown("---")

# 1. Target & Feature Selection
st.subheader("1. Select Target and Features")

# Detect possible target columns
possible_targets = [c for c in df.columns if c.upper() in ["CHURN", "TARGET", "LABEL", "CLASS"]]
if not possible_targets:
    possible_targets = df.columns.tolist()

target_col = st.selectbox(
    "Select the Target column (CHURN)",
    options=possible_targets,
    index=0 if "CHURN" in df.columns else 0
)

# Features
all_features = [c for c in df.columns if c != target_col]
selected_features = st.multiselect(
    "Select features to use for training",
    options=all_features,
    default=all_features
)

if len(selected_features) == 0:
    st.warning("Please select at least one feature.")
    st.stop()

# 2. Preprocessing for Modelling
st.subheader("2. Preprocessing")

# Encode target
le = LabelEncoder()
y = le.fit_transform(df[target_col].astype(str))

# Prepare X
X = df[selected_features].copy()

# Simple encoding for categorical columns
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
for col in cat_cols:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))

# Fill any remaining missing values
X = X.fillna(X.median(numeric_only=True))

st.write(f"Final feature matrix shape: **{X.shape}**")
st.write(f"Target distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

# Train-test split
test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
random_state = 42

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state, stratify=y
)

st.success(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")

# 3. Train LightGBM
st.subheader("3. Train LightGBM Model")

use_optuna = st.checkbox("Use Optuna for hyperparameter tuning (slower)", value=False)

if st.button(" Train Model", type="primary"):

    with st.spinner("Training LightGBM..."):

        if use_optuna:
            try:
                import optuna
                from optuna.integration import LightGBMPruningCallback

                def objective(trial):
                    params = {
                        "objective": "binary",
                        "metric": "auc",
                        "verbosity": -1,
                        "boosting_type": "gbdt",
                        "num_leaves": trial.suggest_int("num_leaves", 16, 64),
                        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
                        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
                        "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
                        "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
                    }
                    model = lgb.LGBMClassifier(**params, n_estimators=300, random_state=42)
                    model.fit(X_train, y_train)
                    preds = model.predict_proba(X_test)[:, 1]
                    return roc_auc_score(y_test, preds)

                study = optuna.create_study(direction="maximize")
                study.optimize(objective, n_trials=20, show_progress_bar=False)

                best_params = study.best_params
                st.write("Best parameters found by Optuna:", best_params)

                model = lgb.LGBMClassifier(**best_params, n_estimators=400, random_state=42)
            except Exception as e:
                st.warning(f"Optuna failed ({e}). Falling back to default LightGBM.")
                model = lgb.LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=42
                )
        else:
            model = lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                n_jobs=-1
            )

        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        # Metrics
        metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
        }
# storing session in memory
        st.session_state["model"] = model
        st.session_state["X_train"] = X_train
        st.session_state["X_test"] = X_test
        st.session_state["y_train"] = y_train
        st.session_state["y_test"] = y_test
        st.session_state["y_pred"] = y_pred
        st.session_state["y_proba"] = y_proba
        st.session_state["feature_names"] = selected_features
        st.session_state["label_encoder"] = le
        st.session_state["metrics"] = metrics
        st.session_state["model_trained"] = True

        st.success("✅ Model trained successfully and saved in session memory!")

# 4. Show Results 
if st.session_state.get("model_trained", False):

    st.markdown("---")
    st.subheader("4. Model Performance")

    metrics = st.session_state["metrics"]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['Accuracy']:.3f}")
    m2.metric("Precision", f"{metrics['Precision']:.3f}")
    m3.metric("Recall", f"{metrics['Recall']:.3f}")
    m4.metric("F1-Score", f"{metrics['F1-Score']:.3f}")
    m5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.3f}")

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(st.session_state["y_test"], st.session_state["y_pred"])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Stayed", "Churned"],
                yticklabels=["Stayed", "Churned"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close()

    # Feature Importance
    st.subheader("Feature Importance (LightGBM)")
    importance = pd.DataFrame({
        "Feature": st.session_state["feature_names"],
        "Importance": st.session_state["model"].feature_importances_
    }).sort_values("Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=importance.head(15), y="Feature", x="Importance", palette="viridis", ax=ax)
    ax.set_title("Top 15 Feature Importances")
    st.pyplot(fig)
    plt.close()

    st.dataframe(importance, use_container_width=True)

    st.success("Model is ready! You can now go to the **Explainability** page.")

else:
    st.info(" Click the **Train Model** button above to start training.")