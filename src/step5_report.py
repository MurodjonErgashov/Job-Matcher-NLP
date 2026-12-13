"""Build reports/index.html, one self-contained page, from the outputs of the earlier steps."""
import json, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .config import *
from .text import TAXONOMY

def quartiles(df, col, order=None):
    g = df.dropna(subset=["salary", col]).groupby(col).salary
    q = g.quantile([0.25, 0.5, 0.75]).unstack()
    q["n"] = g.size()
    q = q.loc[[o for o in order if o in q.index]] if order else q.sort_values(0.5, ascending=False)
    return [[i, r[0.25], r[0.5], r[0.75], int(r.n)] for i, r in q.iterrows()]

JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"

def browser_precision(data):
    """Score the page's own JavaScript matcher on the test CVs, with node or the macOS JavaScript engine."""
    engine = shutil.which("node") or (JSC if Path(JSC).exists() else None)
    if not engine:
        return None
    js = ((ROOT / "web" / "matcher.js").read_text() + ";const D=" + json.dumps(data) + ";const m=buildMatcher(D);"
          "const p=D.cvs.map(c=>m(c.text,10).matches.filter(r=>new RegExp(c.regex,'i').test(r.job[0])).length/10);"
          "(typeof print==='function'?print:console.log)(p.reduce((a,v)=>a+v,0)/p.length)")
    with tempfile.NamedTemporaryFile("w", suffix=".js") as f:
        f.write(js); f.flush()
        run = subprocess.run([engine, f.name], capture_output=True, text=True, check=True)
    return float(run.stdout)

def main():
    load = lambda n: json.loads((OUT / n).read_text())
    df = pd.read_parquet(PROCESSED / "jobs.parquet").merge(pd.read_parquet(PROCESSED / "salary_pred.parquet"), on="job_id")
    stats, salary, matching, clf = load("data_stats.json"), load("salary.json"), load("matching.json"), load("classifiers.json")

    names = [n for g in TAXONOMY.values() for n in g]
    patterns = {n: p for g in TAXONOMY.values() for n, p in g.items()}
    share = df.skills.explode().value_counts() / len(df)
    demand = {g: sorted([[n, float(share.get(n, 0))] for n in items], key=lambda x: -x[1])[:12] for g, items in TAXONOMY.items()}
    demand = {"All skills": sorted([[n, float(share.get(n, 0))] for n in names], key=lambda x: -x[1])[:15], **demand}
    ai = df.skills.apply(lambda s: bool({"Machine learning", "LLMs", "Deep learning", "NLP"} & set(s))).mean()
    lead = ", ".join(f"{n} ({v:.0%})" for n, v in demand["Data & AI"][:3])
    note = f"Among data and AI skills the most requested are {lead}. {ai:.1%} of all ads mention machine learning, deep learning, NLP or LLMs."

    pool = df[df.skills.str.len() >= 3].sample(WEB_SAMPLE_JOBS, random_state=SEED)
    ix = {n: i for i, n in enumerate(names)}
    jobs = [[r.title[:90], str(r.company_name)[:50] if pd.notna(r.company_name) else "", str(r.location)[:40],
             [ix[s] for s in r.skills], round(float(r.salary_pred)), None if np.isnan(r.salary) else round(float(r.salary))]
            for r in pool.itertuples()]
    cvs = [{"name": c["name"], "text": c["text"], "regex": c["relevant_title_regex"]}
           for c in json.loads((ROOT / "data" / "cvs" / "test_cvs.json").read_text())]
    f1 = lambda t: max(m["macro_f1"] for m in clf[t]["models"].values())
    data = {
        "stats": stats, "salary": salary, "matching": matching, "classifiers": clf, "demand": demand, "demandNote": note,
        "salSen": quartiles(df, "seniority", SENIORITY), "salFn": quartiles(df, "function"),
        "patterns": patterns, "skillNames": names, "jobs": jobs, "cvs": cvs, "band": salary["band_multipliers"],
        "tiles": [[f"{stats['clean_rows']:,}", "unique job ads analysed"],
                  [f"{f1('function'):.2f}", "best macro F1, job function"],
                  [f"{matching['methods']['Embeddings + reranker']['precision_at_10']:.0%}", "relevant jobs in the top 10 (test CVs)"],
                  [f"${salary['ridge_tfidf']['mae_usd']/1000:.0f}k", "average salary prediction error"]],
        "limits": [
            "The ads are mostly from the US and from 2023–2024. Salary bands do not apply to the UAE or Europe, and demand has moved since then.",
            f"Only {stats['with_salary']/stats['clean_rows']:.0%} of ads state a usable salary, and those that do are not a random sample.",
            "Skills come from a fixed list of patterns: skills outside it are missed, and a mention is not always a requirement.",
            "Seniority labels are LinkedIn's own field and are not always consistent, which caps how well any model can score.",
            "This is a portfolio project. It should not be used to screen or rank real job applicants; under the EU AI Act that is a high-risk use."],
    }
    data["webPrecision"] = browser_precision(data)
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = (ROOT / "web" / "template.html").read_text()
    html = html.replace("/*MATCHER*/", (ROOT / "web" / "matcher.js").read_text()).replace("/*DATA*/null", blob)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "index.html").write_text(html)
    print("reports/index.html", round(len(html) / 1024), "KB; browser matcher precision@10:", data["webPrecision"])

if __name__ == "__main__":
    main()
