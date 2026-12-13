"""Download the LinkedIn Job Postings dataset (CC BY-SA 4.0, about 160 MB). No login was needed when this was written."""
import urllib.request, zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
z = RAW / "linkedin.zip"
if not z.exists():
    urllib.request.urlretrieve("https://www.kaggle.com/api/v1/datasets/download/arshkon/linkedin-job-postings", z)
zipfile.ZipFile(z).extractall(RAW)
print("ready:", RAW)
