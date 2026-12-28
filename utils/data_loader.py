# utils/data_loader.py
"""
Helper functions for loading and managing data in session state.
"""

import streamlit as st
import pandas as pd


def init_session_state():
    """Initialize all required session state variables."""
    defaults = {
        "raw_df": None,
        "df": None,
        "filename": None,
        "uploaded": False,
        "cleaned": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_data_from_upload(uploaded_file):
    """
    Load CSV from Streamlit uploader and store in session state.
    Returns True if successful.
    """
    try:
        raw = pd.read_csv(uploaded_file)
        raw.columns = [c.strip() for c in raw.columns]

        st.session_state.raw_df = raw.copy()
        st.session_state.df = raw.copy()
        st.session_state.filename = uploaded_file.name
        st.session_state.uploaded = True
        st.session_state.cleaned = False
        return True
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return False


def get_dataframe(prefer_cleaned=True):
    """
    Return the current working dataframe from session state.
    """
    if prefer_cleaned and st.session_state.get("df") is not None:
        return st.session_state.df
    return st.session_state.get("raw_df")


def is_data_loaded():
    """Check if data has been uploaded."""
    return st.session_state.get("uploaded", False) and st.session_state.get("df") is not None