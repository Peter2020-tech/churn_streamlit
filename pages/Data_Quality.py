import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.resolve()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.data_loader import is_data_loaded, init_session_state
from utils.preprocessing import basic_clean
from utils.sidebar import show_sidebar

st.set_page_config(page_title="Data Quality", page_icon="", layout="wide")

init_session_state()

show_sidebar()

BLUE = "#2E86AB"
ORANGE = "#E94F37"
GREEN = "#2A9D8F"

st.title(" Data Quality Checks")

if not is_data_loaded():
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

df = st.session_state.df

st.markdown(
    "Before modelling we check for missing values, duplicates, "
    "ID problems and spelling inconsistencies in categorical columns."
)

# 1. Missing values
st.subheader("1. Missing Values")
missing = pd.DataFrame({
    "Missing values": df.isna().sum(),
    "Missing %": (df.isna().mean() * 100).round(1),
}).sort_values("Missing %", ascending=False)

col_a, col_b = st.columns([1, 1.2])
with col_a:
    st.dataframe(missing, use_container_width=True)

with col_b:
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [ORANGE if v > 0 else GREEN for v in missing["Missing %"]]
    ax.bar(missing.index, missing["Missing %"], color=colors, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(missing["Missing %"]):
        if v > 0:
            ax.text(i, v + 1.5, f"{v}%", ha="center", fontsize=8)
    ax.set_xticklabels(missing.index, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("% of rows missing")
    ax.set_title("Missing values per column")
    ax.set_ylim(0, max(105, missing["Missing %"].max() * 1.2 if len(missing) > 0 else 105))
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig)
    plt.close()

# 2. Duplicates
st.subheader("2. Duplicate Rows")
n_dup = df.duplicated().sum()
st.metric("Fully duplicate rows", f"{n_dup:,}")
if n_dup > 0:
    st.dataframe(df[df.duplicated(keep=False)].head(10), use_container_width=True)

# 3. ID checks
st.subheader("3. Customer ID checks")
id_candidates = [c for c in df.columns if "id" in c.lower() or "pid" in c.lower()]
if id_candidates:
    id_col = id_candidates[0]
    st.write(f"Using column: **`{id_col}`**")
    n_unique = df[id_col].nunique()
    n_null = df[id_col].isna().sum()
    st.write(f"- Unique IDs: **{n_unique:,}**")
    st.write(f"- Missing IDs: **{n_null:,}**")
    if n_unique < len(df):
        st.warning(f"There are {len(df) - n_unique:,} duplicate ID values.")
else:
    st.info("No obvious ID column found.")

# 4. Categorical inspection
st.subheader("4. Categorical columns – value counts")
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
if cat_cols:
    selected_cat = st.selectbox("Select a categorical column to inspect", cat_cols)
    vc = df[selected_cat].value_counts(dropna=False)
    st.dataframe(
        vc.reset_index().rename(columns={"index": selected_cat, selected_cat: "Count"}),
        use_container_width=True
    )
else:
    st.info("No categorical columns detected.")

# ---- Full Cleaning ----
st.markdown("---")
st.subheader("Proper Data Cleaning Actions")

if st.button(" Apply Full Data Cleaning", type="primary"):
    df_clean, constant_cols, id_cols = basic_clean(st.session_state.df)
    original_shape = st.session_state.df.shape

    st.session_state.df = df_clean
    st.session_state.cleaned = True

    st.success("Full data cleaning completed successfully!")
    st.write(f"**Original shape:** {original_shape}")
    st.write(f"**New shape:** {df_clean.shape}")
    st.write(f"**Constant columns removed:** {constant_cols if constant_cols else 'None'}")
    st.write(f"**ID columns removed:** {id_cols if id_cols else 'None'}")
    st.rerun()