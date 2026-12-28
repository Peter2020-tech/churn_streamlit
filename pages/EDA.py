import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.data_loader import is_data_loaded, init_session_state
from utils.sidebar import show_sidebar

st.set_page_config(page_title="EDA", page_icon="📈", layout="wide")

init_session_state()

show_sidebar()

BLUE = "#2E86AB"

st.title("📈 Exploratory Data Analysis")

if not is_data_loaded():
    st.warning("Please upload a Dataset on the Dashboard page first.")
    st.stop()

df = st.session_state.df

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

# Numeric distributions
st.subheader("Numeric Distributions")
if numeric_cols:
    selected_num = st.multiselect(
        "Select numeric columns to plot",
        numeric_cols,
        default=numeric_cols[: min(4, len(numeric_cols))],
    )
    if selected_num:
        n = len(selected_num)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows))
        axes = np.array(axes).reshape(-1)
        for i, col in enumerate(selected_num):
            sns.histplot(df[col].dropna(), kde=True, ax=axes[i], color=BLUE)
            axes[i].set_title(col)
            axes[i].spines[["top", "right"]].set_visible(False)
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
else:
    st.info("No numeric columns found.")

# Categorical
st.subheader("Categorical Distributions")
if cat_cols:
    selected_cat = st.selectbox("Select categorical column", cat_cols, key="eda_cat")
    fig, ax = plt.subplots(figsize=(8, 4))
    order = df[selected_cat].value_counts().index
    sns.countplot(data=df, y=selected_cat, order=order, palette="viridis", ax=ax)
    ax.set_title(f"Distribution of {selected_cat}")
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close()
else:
    st.info("No categorical columns found.")

# Correlation
if len(numeric_cols) >= 2:
    st.subheader("Correlation Heatmap (Numeric Features)")
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Pearson Correlation")
    st.pyplot(fig)
    plt.close()