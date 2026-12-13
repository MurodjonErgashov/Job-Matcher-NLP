"""Every setting that changes a result. These are the decisions to review and defend."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
MODELS = OUT / "models"

SEED = 42
TEST_FRAC, VAL_FRAC = 0.15, 0.15          # split by company, so one employer's templates stay together
MIN_DESC_CHARS = 200
SALARY_RANGE = (20_000, 500_000)          # yearly USD; outside this is treated as a data error
SENIORITY = ["Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive"]
FUNCTION_MIN_ROWS = 800                   # smaller job functions are left out of the classifier
FUNCTION_EXCLUDE = {"OTHR"}

TRANSFORMER = "distilbert-base-uncased"
TRANSFORMER_TRAIN_ROWS = 20_000
TRANSFORMER_EPOCHS = 2
TRANSFORMER_MAX_TOKENS = 192

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RETRIEVE_K, TOP_K = 50, 10
WEB_SAMPLE_JOBS = 3000
