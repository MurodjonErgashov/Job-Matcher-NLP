import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from .config import *
from .text import focus, extract_skills, strip_money

def company_split(df):
    groups = df.company_name.fillna(df.job_id.astype(str))
    rest, test = next(GroupShuffleSplit(1, test_size=TEST_FRAC, random_state=SEED).split(df, groups=groups))
    val_share = VAL_FRAC / (1 - TEST_FRAC)
    tr, va = next(GroupShuffleSplit(1, test_size=val_share, random_state=SEED).split(df.iloc[rest], groups=groups.iloc[rest]))
    split = np.full(len(df), "test", dtype=object)
    split[rest[tr]], split[rest[va]] = "train", "val"
    return split

def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cols = ["job_id", "company_name", "title", "description", "location", "formatted_experience_level",
            "normalized_salary", "currency", "job_posting_url", "remote_allowed"]
    df = pd.read_csv(RAW / "postings.csv", usecols=cols)
    n_raw = len(df)
    df = df.dropna(subset=["title", "description"])
    df = df[df.description.str.len() >= MIN_DESC_CHARS]
    n_long = len(df)
    key = df.description.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df[~key.duplicated()].reset_index(drop=True)

    lo, hi = SALARY_RANGE
    ok = (df.currency == "USD") & df.normalized_salary.between(lo, hi)
    df["salary"] = df.normalized_salary.where(ok)

    js = pd.read_csv(RAW / "jobs" / "job_skills.csv")
    one = js.groupby("job_id").skill_abr.agg(list)
    one = one[one.str.len() == 1].str[0]
    fn = df.job_id.map(one)
    counts = fn[~fn.isin(FUNCTION_EXCLUDE)].value_counts()
    keep = counts[counts >= FUNCTION_MIN_ROWS].index
    names = dict(pd.read_csv(RAW / "mappings" / "skills.csv").values)
    df["function"] = fn.where(fn.isin(keep)).map(names)
    df["seniority"] = df.formatted_experience_level.where(df.formatted_experience_level.isin(SENIORITY))

    df["text"] = [focus(t, d) for t, d in zip(df.title, df.description)]
    df["text_nomoney"] = [strip_money(f"{t}. {d[:4000]}") for t, d in zip(df.title, df.description)]
    df["skills"] = [extract_skills(f"{t}\n{d}") for t, d in zip(df.title, df.description)]
    df["split"] = company_split(df)
    df.drop(columns=["normalized_salary", "currency", "formatted_experience_level"]).to_parquet(PROCESSED / "jobs.parquet")

    stats = {"raw_rows": n_raw, "too_short_or_empty": n_raw - n_long, "duplicate_descriptions": n_long - len(df),
             "clean_rows": len(df), "companies": int(df.company_name.nunique()),
             "with_salary": int(df.salary.notna().sum()), "with_seniority": int(df.seniority.notna().sum()),
             "with_function": int(df.function.notna().sum()), "with_any_skill": int(df.skills.str.len().gt(0).sum()),
             "split": df.split.value_counts().to_dict()}
    OUT.mkdir(exist_ok=True)
    (OUT / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
