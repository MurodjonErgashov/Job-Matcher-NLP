import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from .config import *

class Matcher:
    def __init__(self):
        self.jobs = pd.read_parquet(PROCESSED / "jobs.parquet")
        self.embedder = SentenceTransformer(EMBEDDER)
        self.reranker = CrossEncoder(RERANKER)
        path = OUT / "job_embeddings.npy"
        if path.exists() and len(np.load(path, mmap_mode="r")) == len(self.jobs):
            self.emb = np.load(path)
        else:
            self.emb = self.embedder.encode(self.jobs.text.tolist(), batch_size=128, normalize_embeddings=True,
                                            show_progress_bar=True).astype("float32")
            np.save(path, self.emb)
        self._tfidf = None

    def embed_search(self, cv: str, k: int):
        q = self.embedder.encode([cv], normalize_embeddings=True)[0]
        sims = np.einsum("ij,j->i", self.emb, q)
        top = np.argpartition(-sims, k)[:k]
        return top[np.argsort(-sims[top])]

    def rerank_search(self, cv: str, k: int):
        cands = self.embed_search(cv, RETRIEVE_K)
        scores = self.reranker.predict([(cv[:1500], self.jobs.text.iat[i]) for i in cands])
        return cands[np.argsort(-scores)][:k]

    def tfidf_search(self, cv: str, k: int):
        if self._tfidf is None:
            vec = TfidfVectorizer(min_df=3, max_features=100_000, sublinear_tf=True, stop_words="english")
            self._tfidf = vec, vec.fit_transform(self.jobs.text)
        vec, X = self._tfidf
        sims = (X @ vec.transform([cv]).T).toarray().ravel()
        return np.argsort(-sims)[:k]
