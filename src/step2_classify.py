"""Seniority and function classifiers: majority -> TF-IDF + logistic regression -> fine-tuned DistilBERT."""
import json, sys, time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from .config import *

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

def score(y, pred, seconds, n):
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "sec_per_1000_ads": seconds / n * 1000}

def tfidf(train, test, target):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=120_000, sublinear_tf=True)
    clf = LogisticRegression(C=4, max_iter=400)
    clf.fit(vec.fit_transform(train.text), train[target])
    t = time.time()
    pred = clf.predict(vec.transform(test.text))
    sec = time.time() - t
    return pred, sec, (vec, clf)

def finetune(train, test, labels, target):
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(TRANSFORMER)
    model = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER, num_labels=len(labels)).to(DEVICE)
    enc = lambda texts: tok(list(texts), truncation=True, max_length=TRANSFORMER_MAX_TOKENS, padding="max_length", return_tensors="pt")
    X, y = enc(train.text), torch.tensor([labels.index(v) for v in train[target]])
    bs, steps = 32, (len(y) // 32) * TRANSFORMER_EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.05, total_iters=steps)
    model.train()
    for epoch in range(TRANSFORMER_EPOCHS):
        order = torch.randperm(len(y))
        for i in range(len(y) // bs):
            b = order[i * bs:(i + 1) * bs]
            loss = model(input_ids=X["input_ids"][b].to(DEVICE), attention_mask=X["attention_mask"][b].to(DEVICE),
                         labels=y[b].to(DEVICE)).loss
            loss.backward(); opt.step(); sched.step(); opt.zero_grad()
            if i % 100 == 0: print(f"  {target} epoch {epoch+1} step {i}/{len(y)//bs} loss {loss.item():.3f}", flush=True)
    model.eval()
    t, preds = time.time(), []
    with torch.no_grad():
        for i in range(0, len(test), 64):
            x = enc(test.text.iloc[i:i + 64]).to(DEVICE)
            preds += model(**x).logits.argmax(-1).tolist()
    sec = time.time() - t
    model.save_pretrained(MODELS / target); tok.save_pretrained(MODELS / target)
    return np.array(labels)[preds], sec

def main(skip_transformer=False):
    MODELS.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROCESSED / "jobs.parquet")
    path = OUT / "classifiers.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for target in ["seniority", "function"]:
        d = df.dropna(subset=[target])
        train, test = d[d.split == "train"], d[d.split == "test"]
        small = train.sample(min(TRANSFORMER_TRAIN_ROWS, len(train)), random_state=SEED)
        labels = [l for l in (SENIORITY if target == "seniority" else sorted(d[target].unique())) if l in set(train[target])]
        r = results.get(target, {})
        r.update(train_rows=len(train), test_rows=len(test), classes=len(labels), models=r.get("models", {}))
        m = r["models"]
        majority = train[target].mode()[0]
        m["Majority class"] = score(test[target], [majority] * len(test), 0, len(test))
        pred, sec, fitted = tfidf(train, test, target)
        m["TF-IDF + logistic regression (all training rows)"] = score(test[target], pred, sec, len(test))
        joblib.dump(fitted, MODELS / f"{target}_tfidf.joblib")
        r["per_class"] = {k: v for k, v in classification_report(test[target], pred, output_dict=True, zero_division=0).items() if k in labels}
        p2, s2, _ = tfidf(small, test, target)
        m[f"TF-IDF + logistic regression ({len(small):,} rows)"] = score(test[target], p2, s2, len(test))
        # Break it on purpose: how much does the model lean on the title?
        strip = lambda x: x.assign(text=[t.split(". ", 1)[-1] for t in x.text])
        p3, s3, _ = tfidf(strip(train), strip(test), target)
        r["without_title_macro_f1"] = f1_score(test[target], p3, average="macro")
        if not skip_transformer:
            p4, s4 = finetune(small, test, labels, target)
            m[f"Fine-tuned DistilBERT ({len(small):,} rows)"] = score(test[target], p4, s4, len(test))
        results[target] = r
        path.write_text(json.dumps(results, indent=2))
        print(target, json.dumps(m, indent=2), flush=True)

if __name__ == "__main__":
    main("--skip-transformer" in sys.argv)
