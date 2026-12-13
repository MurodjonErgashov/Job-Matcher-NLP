"""Do the US-trained classifiers transfer? Scores the ads you put in data/external/uae_eu_postings.csv.

    uv run python scripts/score_external.py

title and description are required. Fill seniority and function by hand to get accuracy;
use the same names as in src/config.py (seniority) and data/raw/mappings/skills.csv (function).
"""
import sys
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import MODELS
from src.text import extract_skills, focus

def main():
    df = pd.read_csv(ROOT / "data" / "external" / "uae_eu_postings.csv").dropna(subset=["title", "description"])
    if df.empty:
        sys.exit("No ads yet. Add rows to data/external/uae_eu_postings.csv, then run this again.")
    text = [focus(t, d) for t, d in zip(df.title, df.description)]
    for target in ["seniority", "function"]:
        vec, clf = joblib.load(MODELS / f"{target}_tfidf.joblib")
        df[f"predicted_{target}"] = clf.predict(vec.transform(text))
        known = df[df[target].notna()]
        if len(known):
            print(f"{target}: accuracy {(known[target] == known[f'predicted_{target}']).mean():.0%} on {len(known)} labelled ads")
    df["skills"] = [", ".join(extract_skills(f"{t}\n{d}")) for t, d in zip(df.title, df.description)]
    print(df[["title", "predicted_seniority", "predicted_function", "skills"]].to_string(index=False))

if __name__ == "__main__":
    main()
