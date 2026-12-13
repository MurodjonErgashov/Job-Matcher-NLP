from src.text import extract_skills, sections, strip_money

def test_money_is_removed():
    out = strip_money("Pay $80,000 - $95k, or 120,000 AED 30000. Python 3 and 5 years.")
    assert not any(x in out for x in ["80,000", "95k", "120,000", "30000"]) and "5 years" in out

def test_skills():
    found = extract_skills("Python, SQL, C++ and Microsoft Excel. You will excel in a team.")
    assert {"Python", "SQL", "C++", "Excel"} <= set(found)
    assert "Excel" not in extract_skills("You will excel in this role")
    assert "JavaScript" not in extract_skills("Java developer")

def test_sections():
    s = sections("About us\nWe sell.\nRequirements:\nSQL\nBenefits\nDental")
    assert "SQL" in s["requirements"] and "Dental" not in s["requirements"]
