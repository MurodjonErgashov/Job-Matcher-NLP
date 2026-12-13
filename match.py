"""Match your own CV:  uv run python match.py path/to/cv.pdf   (runs locally, nothing is uploaded)"""
import sys
from pathlib import Path
import joblib
from pypdf import PdfReader
from src.config import MODELS, TOP_K
from src.matcher import Matcher
from src.text import extract_skills, strip_money

def main(path):
    p = Path(path)
    cv = "\n".join(pg.extract_text() for pg in PdfReader(p).pages) if p.suffix == ".pdf" else p.read_text()
    m = Matcher()
    vec, model, (lo, hi) = joblib.load(MODELS / "salary.joblib")
    mine = set(extract_skills(cv))
    print(f"\nSkills found in CV: {', '.join(sorted(mine)) or 'none'}\n")
    for rank, i in enumerate(m.rerank_search(cv, TOP_K), 1):
        j = m.jobs.iloc[i]
        mid = float(__import__("numpy").exp(model.predict(vec.transform([strip_money(j.text_nomoney)]))[0]))
        gap = [s for s in j.skills if s not in mine]
        print(f"{rank:2}. {j.title} | {j.company_name} | {j.location}\n    estimated ${mid*lo:,.0f}-${mid*hi:,.0f} | missing: {', '.join(gap[:6]) or 'nothing listed'}\n    {j.job_posting_url}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
