from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path

def load_or_generate(path: str | Path = "data/credit.csv", n: int = 5000, seed: int = 42) -> pd.DataFrame:
    path = Path(path)
    if path.exists():
        df = pd.read_csv(path)
        return df
    rng = np.random.default_rng(seed)
    income = rng.normal(70000, 25000, n).clip(15000, 250000)
    loan_amt = rng.normal(20000, 10000, n).clip(500, 150000)
    rate = rng.uniform(0.02, 0.25, n)
    term_mo = rng.integers(12, 84, n)
    home_value = (loan_amt / rng.uniform(0.2, 0.9, n)).clip(50000, 1000000)
    late_12m = rng.poisson(0.4, n)
    credit_util = rng.uniform(0.05, 1.2, n).clip(0, 1.5)
    fico = rng.normal(690, 70, n).clip(300, 850)
    # default probability function
    logit = -5.0 + 0.00004*loan_amt + 3.0*rate + 0.6*credit_util - 0.003*(fico-700) + 0.12*late_12m
    p_default = 1/(1+np.exp(-logit))
    default = rng.binomial(1, p_default)
    df = pd.DataFrame({
        "income": income, "loan_amount": loan_amt, "interest_rate": rate,
        "term_months": term_mo, "home_value": home_value, "late_12m": late_12m,
        "credit_utilization": credit_util, "fico": fico, "default": default
    })
    return df
