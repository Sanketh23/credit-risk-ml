# Credit Risk Prediction (AI/ML)

Production-ready, lightweight ML pipeline for predicting credit default probability.

## Features
- Clean data pipeline with feature engineering (DTI, LTV, delinquency ratios)
- Models: Logistic Regression, Random Forest, Gradient Boosting
- Cross-validation + metrics (ROC AUC, PR AUC, F1, KS)
- Streamlit dashboard for scoring and exploration
- Easy CSV input with schema validation

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python src/models.py --train
# Optional: run dashboard
streamlit run src/app_streamlit.py
```
Data can be provided via `data/credit.csv`. If missing, a synthetic dataset is generated.

## Repo Structure
```
src/
  data.py           # IO + synthetic data
  features.py       # feature engineering
  models.py         # training & evaluation CLI
  evaluate.py       # extra metrics utils
  app_streamlit.py  # Streamlit UI
notebooks/          # put EDA notebooks here
data/               # place credit.csv here (optional)
```

## CLI
```bash
python src/models.py --train --model gb
python src/models.py --score --input data/credit.csv --output data/scored.csv
```
