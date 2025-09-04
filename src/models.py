import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from data import load_or_generate
from features import engineer, FEATURES
from evaluate import compute_metrics

MODEL_PATH = "data/model.joblib"

def build_model(kind: str = "gb"):
    if kind == "lr":
        clf = Pipeline([("scaler", StandardScaler(with_mean=False)), ("lr", LogisticRegression(max_iter=1000))])
    elif kind == "rf":
        clf = RandomForestClassifier(n_estimators=300, max_depth=None, n_jobs=-1, random_state=42)
    else:
        clf = GradientBoostingClassifier(random_state=42)
    return clf

def train(kind: str = "gb"):
    df = load_or_generate()
    df = engineer(df)
    X = df[FEATURES].values
    y = df["default"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = build_model(kind)
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:,1]
    metrics = compute_metrics(y_te, prob)
    print("Metrics:", metrics)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")

def score(input_csv: str, output_csv: str):
    import joblib
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feats = bundle["features"]
    df = pd.read_csv(input_csv)
    df_eng = engineer(df)
    prob = model.predict_proba(df_eng[feats])[:,1]
    out = df.copy()
    out["pd_default"] = prob
    out.to_csv(output_csv, index=False)
    print(f"Scored -> {output_csv}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--model", default="gb", choices=["gb","rf","lr"])
    ap.add_argument("--input", default="data/credit.csv")
    ap.add_argument("--output", default="data/scored.csv")
    args = ap.parse_args()
    if args.train:
        train(args.model)
    if args.score:
        score(args.input, args.output)
