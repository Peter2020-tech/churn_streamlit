import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from pathlib import Path

# Path 
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import init_session_state, is_data_loaded
from utils.sidebar import show_sidebar

# Page config
st.set_page_config(
    page_title="Explainability",
    page_icon="",
    layout="wide"
)

# Init + Sidebar
init_session_state()
show_sidebar()

st.title(" Model Explainability")
st.markdown("**SHAP • LIME • InterpretML • DiCE Counterfactuals**")

# Checks
if not is_data_loaded():
    st.warning("Please upload a dataset on the Home page first.")
    st.stop()

if not st.session_state.get("model_trained", False):
    st.warning(" No trained model found. Please go to the **Model** page and train a model first.")
    st.stop()

model = st.session_state["model"]
X_train = st.session_state["X_train"]
X_test = st.session_state["X_test"]
y_test = st.session_state["y_test"]
feature_names = st.session_state["feature_names"]
y_proba = st.session_state.get("y_proba", None)

df = st.session_state.df

# Status
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Dataset", st.session_state.get("filename", "—"))
with col2:
    st.metric("Model", "LightGBM")
with col3:
    st.metric("Features", len(feature_names))
with col4:
    st.metric("Test samples", f"{X_test.shape[0]:,}")

st.markdown("---")

# Tabs
tab_shap, tab_lime, tab_interpret, tab_dice = st.tabs(
    [" SHAP", " LIME", " InterpretML", " DiCE"]
)

# SHAP TABLE
with tab_shap:
    st.subheader("SHAP – SHapley Additive exPlanations")

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

        if isinstance(shap_values, list):
            shap_values_plot = shap_values[1]          # positive class (churn)
            expected_value = explainer.expected_value[1]
        else:
            shap_values_plot = shap_values
            expected_value = explainer.expected_value

        st.markdown("### 1. Global Feature Importance")
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values_plot, X_test, feature_names=feature_names,
                          plot_type="bar", show=False)
        st.pyplot(fig)
        plt.close()

        st.markdown("### 2. Beeswarm Plot (Impact of features)")
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values_plot, X_test, feature_names=feature_names, show=False)
        st.pyplot(fig)
        plt.close()

        st.markdown("### 3. Local Explanation (Waterfall) for a single customer")
        idx = st.slider("Select test instance index", 0, len(X_test)-1, 0, key="shap_idx")

        st.write(f"**Prediction probability of churn:** {y_proba[idx]:.3f}" if y_proba is not None else "")

        # Waterfall plot
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots._waterfall.waterfall_legacy(
            expected_value,
            shap_values_plot[idx],
            feature_names=feature_names,
            max_display=12,
            show=False
        )
        st.pyplot(fig)
        plt.close()

        st.success("SHAP explanations generated.")

    except Exception as e:
        st.error(f"SHAP error: {e}")
        st.info("Make sure `shap` is installed: `pip install shap`")

#  LIME TABLE
with tab_lime:
    st.subheader("LIME – Local Interpretable Model-agnostic Explanations")

    try:
        from lime.lime_tabular import LimeTabularExplainer

        explainer = LimeTabularExplainer(
            training_data=np.array(X_train),
            feature_names=feature_names,
            class_names=["Stayed", "Churned"],
            mode="classification",
            discretize_continuous=True
        )

        idx = st.slider("Select test instance index", 0, len(X_test)-1, 0, key="lime_idx")

        st.write(f"**Actual label:** {'Churned' if y_test[idx] == 1 else 'Stayed'}")
        if y_proba is not None:
            st.write(f"**Predicted probability of churn:** {y_proba[idx]:.3f}")

        if st.button("Generate LIME Explanation", key="lime_btn"):
            with st.spinner("Generating LIME explanation..."):
                exp = explainer.explain_instance(
                    data_row=np.array(X_test.iloc[idx]),
                    predict_fn=model.predict_proba,
                    num_features=10
                )

                # Show as matplotlib figure
                fig = exp.as_pyplot_figure()
                st.pyplot(fig)
                plt.close()

                st.markdown("#### Feature contributions")
                st.dataframe(pd.DataFrame(exp.as_list(), columns=["Feature", "Weight"]))

        st.success("LIME is ready. Select an instance and click the button.")

    except Exception as e:
        st.error(f"LIME error: {e}")
        st.info("Make sure `lime` is installed: `pip install lime`")

#  InterpretML (simple version)
with tab_interpret:
    st.subheader("InterpretML – Explainable Boosting Machine (EBM)")

    st.info(
        "InterpretML (EBM) is an inherently interpretable model. "
        "For this dashboard we keep the LightGBM model and show its built-in feature importance. "
        "Full EBM training can be added later if needed."
    )

    # Show LightGBM feature importance 
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=importance_df.head(15), y="Feature", x="Importance", palette="magma", ax=ax)
    ax.set_title("LightGBM Feature Importance (Global Explanation)")
    st.pyplot(fig)
    plt.close()

    st.dataframe(importance_df, use_container_width=True)

#  DiCE TABLE
with tab_dice:
    st.subheader("DiCE – Diverse Counterfactual Explanations")
    st.markdown(
        "DiCE answers: **What minimal changes would make this customer stay instead of churn?**"
    )

    try:
        import dice_ml
        from dice_ml import Dice

        # Prepare data for DiCE
        target_col = None
        for col in df.columns:
            if col.upper() in ["CHURN", "TARGET", "LABEL"]:
                target_col = col
                break

        if target_col is None:
            st.error("Could not find the target column (CHURN).")
            st.stop()
       
        dice_data = X_train.copy()
        dice_data[target_col] = st.session_state["y_train"]

        continuous_features = feature_names

        data_dice = dice_ml.Data(
            dataframe=dice_data,
            continuous_features=continuous_features,
            outcome_name=target_col
        )

        # DiCE model wrapper
        model_dice = dice_ml.Model(model=model, backend="sklearn")

    
        exp_dice = Dice(data_dice, model_dice, method="random")

        st.markdown("### Generate Counterfactuals")
        idx = st.slider("Select a test instance (preferably a predicted churner)", 
                        0, len(X_test)-1, 0, key="dice_idx")

        query_instance = X_test.iloc[[idx]]

        st.write("**Original instance:**")
        st.dataframe(query_instance)

        if y_proba is not None:
            st.write(f"Predicted churn probability: **{y_proba[idx]:.3f}**")

        num_cfs = st.slider("Number of counterfactuals to generate", 1, 5, 3)

        if st.button("Generate Counterfactuals", type="primary"):
            with st.spinner("Generating diverse counterfactuals..."):
                dice_exp = exp_dice.generate_counterfactuals(
                    query_instance,
                    total_CFs=num_cfs,
                    desired_class="opposite"
                )

                st.success("Counterfactuals generated!")
                st.markdown("### Counterfactual Examples")
                st.write(dice_exp.visualize_as_dataframe(show_only_changes=True))

                # Also show full dataframe
                cf_df = dice_exp.cf_examples_list[0].final_cfs_df
                st.dataframe(cf_df)

    except Exception as e:
        st.error(f"DiCE error: {e}")
        st.info(
            "Make sure `dice-ml` is installed:\n\n"
            "`pip install dice-ml`"
        )
        st.code(str(e))

# Footer
st.markdown("---")
st.caption(
    "All explanations use the LightGBM model trained on the Model page and stored in session state."
)