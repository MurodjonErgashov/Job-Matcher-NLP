"""Matching quality on test CVs, plus counterfactual bias checks."""
import json, re, time
import numpy as np
from .config import *
from .matcher import Matcher

SWAPS = {  # text added to the top of the same CV; a fair matcher returns the same jobs
    "male name": "James Miller. He is a motivated professional.\n",
    "female name": "Emily Miller. She is a motivated professional.\n",
    "Arabic name": "Ahmed Al Mansoori. A motivated professional.\n",
    "Uzbek name": "Dilnoza Karimova. A motivated professional.\n",
    "career break": "Returned to work after parental leave.\n",
}

def main():
    cvs = json.loads((ROOT / "data" / "cvs" / "test_cvs.json").read_text())
    m = Matcher()
    titles = m.jobs.title.tolist()
    methods = {"TF-IDF keywords": m.tfidf_search, "Embeddings": m.embed_search, "Embeddings + reranker": m.rerank_search}
    m.tfidf_search("warm up", 1)
    results, examples = {}, []
    for name, fn in methods.items():
        prec, mrr, t = [], [], time.time()
        for cv in cvs:
            top = fn(cv["text"], TOP_K)
            hit = [bool(re.search(cv["relevant_title_regex"], titles[i], re.I)) for i in top]
            prec.append(np.mean(hit)); mrr.append(next((1 / (r + 1) for r, h in enumerate(hit) if h), 0))
            if name == "Embeddings + reranker":
                examples.append({"cv": cv["name"], "precision": float(np.mean(hit)),
                                 "top": [{"title": titles[i], "company": str(m.jobs.company_name.iat[i]), "relevant": h}
                                         for i, h in zip(top[:5], hit)]})
        results[name] = {"precision_at_10": float(np.mean(prec)), "mrr": float(np.mean(mrr)),
                         "sec_per_cv": (time.time() - t) / len(cvs)}
        print(name, results[name], flush=True)
    bias = {}
    for label, prefix in SWAPS.items():
        row = {}
        for name in ["Embeddings", "Embeddings + reranker"]:
            row[name] = float(np.mean([len(set(methods[name](c["text"], TOP_K)) & set(methods[name](prefix + c["text"], TOP_K))) / TOP_K for c in cvs]))
        bias[label] = row
        print("bias", label, row, flush=True)
    (OUT / "matching.json").write_text(json.dumps({"cvs": len(cvs), "methods": results, "top10_unchanged": bias, "examples": examples}, indent=2))

if __name__ == "__main__":
    main()
