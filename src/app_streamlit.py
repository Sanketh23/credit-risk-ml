import streamlit as st
import pandas as pd
from data import load_or_generate
from features import engineer, FEATURES
import joblib
from pathlib import Path

st.set_page_config(page_title="Credit Risk (AI/ML)", layout="wide")
st.title("Credit Risk Prediction • AI/ML")

tab1, tab2 = st.tabs(["Score Data", "Train/View"])

with tab1:
    st.subheader("Upload CSV to Score")
    f = st.file_uploader("credit.csv", type=["csv"])
    model_path = Path("data/model.joblib")
    if not model_path.exists():
        st.warning("No trained model found. Train one in the 'Train/View' tab.")
    if f and model_path.exists():
        df = pd.read_csv(f)
        bundle = joblib.load(model_path)
        model = bundle["model"]
        feats = bundle["features"]
        df_eng = engineer(df)
        prob = model.predict_proba(df_eng[feats])[:,1]
        df_out = df.copy()
        df_out["pd_default"] = prob
        st.dataframe(df_out.head(50))
        st.download_button("Download Scored CSV", data=df_out.to_csv(index=False), file_name="scored.csv")

with tab2:
    st.subheader("Preview / Quick Train")
    df = load_or_generate()
    st.write("Sample of data:")
    st.dataframe(df.head(20))
    if st.button("Train Gradient Boosting Model"):
        import subprocess, sys
        subprocess.run([sys.executable, "src/models.py", "--train", "--model", "gb"])
        st.success("Model trained and saved to data/model.joblib")
