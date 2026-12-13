import json, re
from .config import ROOT

TAXONOMY = json.loads((ROOT / "src" / "skills.json").read_text())
PATTERNS = {name: re.compile(p, re.I) for group in TAXONOMY.values() for name, p in group.items()}

_REQ = re.compile(r"^\W*(requirements?|qualifications?|(?:required|preferred|minimum|basic) (?:skills|qualifications|experience)|"
                  r"what you(?:'|’)?(?:ll)? (?:need|bring)|who you are|skills(?: and |\s*&\s*)?(?:experience|abilities)?)\b", re.I)
_RESP = re.compile(r"^\W*((?:key |job |primary )?responsibilities|duties|what you(?:'|’)?ll do|the role|job description|essential functions)\b", re.I)
_OTHER = re.compile(r"^\W*(benefits|perks|about (?:us|the company)|equal (?:employment )?opportunity|compensation|pay range|salary|why join)\b", re.I)
_MONEY = re.compile(r"(?:[$€£]|\b(?:USD|AED|EUR|GBP)\s?)\s?\d[\d,.]*\s?[kKmM]?|\b\d{2,3}(?:,\d{3})+\b|\b\d{2,3}\s?[kK]\b")

def sections(description: str) -> dict:
    """Split an ad on heading lines. Ads without headings stay entirely in 'other'."""
    out, current = {"responsibilities": [], "requirements": [], "other": []}, "other"
    for line in description.splitlines():
        if len(line) < 80:
            if _REQ.match(line): current = "requirements"
            elif _RESP.match(line): current = "responsibilities"
            elif _OTHER.match(line): current = "other"
        out[current].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}

def strip_money(text: str) -> str:
    """Remove pay figures so the salary model cannot read the answer from the ad."""
    return _MONEY.sub(" ", text)

def extract_skills(text: str) -> list:
    return [name for name, rx in PATTERNS.items() if rx.search(text)]

def focus(title: str, description: str, chars: int = 1500) -> str:
    """Title plus the most informative part of the ad, for models with short inputs."""
    s = sections(description)
    body = s["requirements"] + "\n" + s["responsibilities"]
    body = body if len(body) > 300 else description
    return f"{title}. {' '.join(body.split())[:chars]}"
