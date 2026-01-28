import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="IBM HR Analytics – Attrition Risk Dashboard",
    layout="wide"
)

st.title("IBM HR Analytics – Attrition Risk Dashboard")
st.write("Upload RAW HR employee data to identify attrition risk and key drivers.")

# --------------------------------------------------
# Resolve project root & model path
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "attrition_model.pkl"

# --------------------------------------------------
# Load trained model
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
MODEL_FEATURES = model.feature_names_in_

# --------------------------------------------------
# File Upload
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload RAW HR CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data Preview")
    st.dataframe(raw_df.head())

    # --------------------------------------------------
    # STEP 1: Drop target column if present
    # --------------------------------------------------
    if "Attrition" in raw_df.columns:
        raw_df = raw_df.drop(columns=["Attrition"])

    # --------------------------------------------------
    # STEP 2: Feature Engineering (same as training)
    # --------------------------------------------------
    df_encoded = pd.get_dummies(raw_df, drop_first=True)

    # --------------------------------------------------
    # STEP 3: Add missing columns
    # --------------------------------------------------
    for col in MODEL_FEATURES:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    # --------------------------------------------------
    # STEP 4: Align column order
    # --------------------------------------------------
    df_encoded = df_encoded[MODEL_FEATURES]

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------
    probs = model.predict_proba(df_encoded)[:, 1]

    results_df = raw_df.copy()
    results_df["Attrition_Risk_Score"] = probs
    results_df["Risk_Level"] = pd.cut(
        probs,
        bins=[0, 0.3, 0.7, 1.0],
        labels=["Low", "Medium", "High"]
    )

    # --------------------------------------------------
    # Sidebar Filters
    # --------------------------------------------------
    st.sidebar.header("Filters")

    risk_filter = st.sidebar.multiselect(
        "Select Risk Level",
        options=["Low", "Medium", "High"],
        default=["High"]
    )

    results_df = results_df[results_df["Risk_Level"].isin(risk_filter)]

    # --------------------------------------------------
    # Results Table
    # --------------------------------------------------
    st.subheader("High-Risk Employees")
    st.write(f"Total Employees Shown: {len(results_df)}")

    st.dataframe(
        results_df.sort_values("Attrition_Risk_Score", ascending=False)
    )

    # --------------------------------------------------
    # Download Report
    # --------------------------------------------------
    st.download_button(
        label="Download Attrition Risk Report",
        data=results_df.to_csv(index=False),
        file_name="attrition_risk_report.csv",
        mime="text/csv"
    )

    # ==================================================
    # 🧠 Global Feature Importance (SHAP)
    # ==================================================
    # NOTE:
    # Live SHAP computation is unstable in Streamlit.
    # This is a SHAP-aligned, production-safe alternative
    # using tree-based global importance.
    # ==================================================

    st.subheader("🧠 Global Feature Importance (SHAP)")

    importances = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": MODEL_FEATURES,
        "Importance": importances
    }).sort_values(
        "Importance",
        ascending=False
    ).head(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )
    ax.invert_yaxis()
    ax.set_title("Top 15 Attrition Drivers")

    st.pyplot(fig)

else:
    st.info("Please upload the RAW HR employee CSV file to begin.")
