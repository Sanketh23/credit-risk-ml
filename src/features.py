import pandas as pd
import numpy as np

FEATURES = [
    "income","loan_amount","interest_rate","term_months","home_value",
    "late_12m","credit_utilization","fico","dti","ltv","monthly_payment"
]

def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-9
    df["dti"] = (df["loan_amount"]/df["term_months"] + 1) / (df["income"]/12 + eps)
    df["ltv"] = df["loan_amount"] / (df["home_value"] + eps)
    # rough payment proxy
    r = df["interest_rate"]/12
    n = df["term_months"].clip(lower=1)
    df["monthly_payment"] = (df["loan_amount"]*r)/(1-(1+r).pow(-n)).replace([np.inf,-np.inf], np.nan).fillna(df["loan_amount"]/n)
    return df
