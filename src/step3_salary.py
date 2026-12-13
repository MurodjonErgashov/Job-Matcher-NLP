"""Salary band: ridge on log salary, with the band taken from validation-set errors."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from .config import *

def metrics(y, pred):
    return {"mae_usd": float(np.mean(np.abs(y - pred))), "median_abs_pct_error": float(np.median(np.abs(y - pred) / y))}

def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED / "jobs.parquet")
    d = df.dropna(subset=["salary"])
    tr, va, te = (d[d.split == s] for s in ["train", "val", "test"])

    med = tr.groupby("seniority").salary.median()
    base = te.seniority.map(med).fillna(tr.salary.median())

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=150_000, sublinear_tf=True)
    model = Ridge(alpha=1.0).fit(vec.fit_transform(tr.text_nomoney), np.log(tr.salary))
    res = np.log(va.salary) - model.predict(vec.transform(va.text_nomoney))
    q10, q25, q75, q90 = np.quantile(res, [0.1, 0.25, 0.75, 0.9])
    point = model.predict(vec.transform(te.text_nomoney))
    y = te.salary.to_numpy()
    out = {"train_rows": len(tr), "test_rows": len(te),
           "baseline_median_by_seniority": metrics(y, base.to_numpy()),
           "ridge_tfidf": metrics(y, np.exp(point)),
           "coverage_50pct_band": float(np.mean((y >= np.exp(point + q25)) & (y <= np.exp(point + q75)))),
           "coverage_80pct_band": float(np.mean((y >= np.exp(point + q10)) & (y <= np.exp(point + q90)))),
           "band_multipliers": [float(np.exp(q25)), float(np.exp(q75))]}
    joblib.dump((vec, model, out["band_multipliers"]), MODELS / "salary.joblib")
    (OUT / "salary.json").write_text(json.dumps(out, indent=2))
    df["salary_pred"] = np.exp(model.predict(vec.transform(df.text_nomoney)))
    df[["job_id", "salary_pred"]].to_parquet(PROCESSED / "salary_pred.parquet")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
