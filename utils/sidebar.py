import streamlit as st
from utils.data_loader import load_data_from_upload, is_data_loaded

def show_sidebar():
    """
    Display the common sidebar on every page:
    - Upload dataset
    - Session status
    """
    with st.sidebar:
        st.title(" Churn Dashboard")
        st.markdown("**MSc Artificial Intelligence Technology**")
        st.markdown("---")

        st.subheader("1. Upload Dataset")
        uploaded_file = st.file_uploader(
            "Upload your CSV file",
            type=["csv"],
            help="Upload once – data stays in memory for the whole session",
            key="global_uploader"   # important: unique key
        )

        if uploaded_file is not None:
            if (not st.session_state.get("uploaded", False)) or (st.session_state.get("filename") != uploaded_file.name):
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
                st.warning(" Data is clean in Quality page already")
        else:
            st.warning("No dataset uploaded yet")

        st.markdown("---")
        st.caption("Data stays in memory until you refresh the page.")