"""
Explainable Customer Churn Prediction for a Subscription Service
MSc Artificial Intelligence Technology
---------------------------------------------------------------
Home page – Upload dataset (session-persistent) + Overview
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path


current_dir = Path(__file__).parent.resolve()
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from utils.data_loader import init_session_state, load_data_from_upload, is_data_loaded

# Page config 
st.set_page_config(
    page_title="Explainable Customer Churn Prediction",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Colours
BLUE = "#2E86AB"
ORANGE = "#E94F37"
GREEN = "#2A9D8F"

# Initialise session state
init_session_state()

# Sidebar nav
with st.sidebar:
    st.title(" Churn Dashboard")
    st.markdown("**MSc Artificial Intelligence Technology**")
    st.markdown("---")

    st.subheader("1. Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        help="Upload once – data stays in memory for the whole session",
    )

    if uploaded_file is not None:
        if (not st.session_state.uploaded) or (st.session_state.filename != uploaded_file.name):
            success = load_data_from_upload(uploaded_file)
            if success:
                st.success(f"✅ Loaded: **{uploaded_file.name}**")
                st.info(f"Shape: {st.session_state.df.shape[0]:,} rows × {st.session_state.df.shape[1]} columns")
        else:
            st.success(f"✅ Using cached data: **{st.session_state.filename}**")

    st.markdown("---")
    st.subheader("Session Status")
    if is_data_loaded():
        st.success("Dataset loaded in memory")
        st.write(f"**File:** `{st.session_state.filename}`")
        st.write(f"**Rows:** {st.session_state.df.shape[0]:,}")
        st.write(f"**Columns:** {st.session_state.df.shape[1]}")
        if st.session_state.get("cleaned", False):
            st.success("Data has been cleaned")
        else:
            st.warning("Data not yet cleaned")
    else:
        st.warning("No dataset uploaded yet")

    st.markdown("---")
    st.caption("Data stays in memory until you refresh the page.")

# Main content
st.title("Explainable Customer Churn Prediction")
st.markdown("**Subscription Service • MSc Artificial Intelligence Technology**")

if not is_data_loaded():
    st.info(
        " Please Upload your Dataset to Begin the Analysis in Details.\n\n"
    )
    st.stop()

df = st.session_state.df

# Overview
st.header("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Customers", f"{df.shape[0]:,}")
with col2:
    st.metric("Features", df.shape[1])
with col3:
    if "CHURN" in df.columns:
        churn_rate = df["CHURN"].value_counts(normalize=True).get("Yes", 0) * 100
        st.metric("Churn Rate", f"{churn_rate:.1f}%")
    else:
        st.metric("Churn Rate", "N/A")
with col4:
    missing_pct = df.isna().sum().sum() / (df.shape[0] * df.shape[1]) * 100
    st.metric("Missing Values", f"{missing_pct:.1f}%")

st.subheader("First look at the data")
st.dataframe(df.head(10), use_container_width=True)

st.subheader("Column Information")
info_df = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Non-Null Count": df.notna().sum().values,
    "Null Count": df.isna().sum().values,
    "Unique Values": [df[c].nunique() for c in df.columns],
})
st.dataframe(info_df, use_container_width=True, hide_index=True)

# Class balance
if "CHURN" in df.columns:
    st.subheader("Target Variable – Class Balance (CHURN)")
    counts = df["CHURN"].value_counts()

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["Stayed (No)", "Churned (Yes)"],
        [counts.get("No", 0), counts.get("Yes", 0)],
        color=[BLUE, ORANGE],
        edgecolor="black",
        linewidth=0.7,
    )
    for bar, v in zip(bars, [counts.get("No", 0), counts.get("Yes", 0)]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(counts.values) * 0.02,
            f"{v:,} ({v / len(df):.1%})",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_ylabel("Number of customers")
    ax.set_title("Class balance of the target (CHURN)")
    ax.set_ylim(0, max(counts.values) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close()