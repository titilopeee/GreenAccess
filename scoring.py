"""Scoring logic for the GreenAccess app (kept separate from the UI so it can be tested)."""
import json
import math
from pathlib import Path

DATA = Path(__file__).parent / "data"
MODEL = json.loads((DATA / "model.json").read_text())

EDUCATION = {"Primary or less": 1, "Secondary": 2, "Tertiary": 3}
INCOME = {"Poorest 20%": 1, "Second 20%": 2, "Middle 20%": 3, "Fourth 20%": 4, "Richest 20%": 5}

# Business sustainability checklist: transparent, equal-weighted practices
GREEN_PRACTICES = {
    "energy_efficient": "Uses energy-efficient equipment, lighting or appliances",
    "renewable": "Uses solar or other renewable energy (fully or partly)",
    "monitors_energy": "Tracks energy / fuel use and costs",
    "low_generator": "Rarely or never relies on a diesel/petrol generator",
    "waste": "Reduces, reuses or recycles waste",
    "water": "Saves water or manages it efficiently",
    "local_inputs": "Sources inputs locally or sustainably",
    "digital_records": "Keeps digital (paperless) records and uses digital payments",
}


def _terms(profile):
    """Turn a profile dict into the model's input terms (mirrors training)."""
    age10 = (profile["age"] - 40) / 10
    t = {
        "female": float(profile["female"]), "female_missing": 0.0,
        "in_workforce": float(profile["in_workforce"]), "in_workforce_missing": 0.0,
        "urban": float(profile["urban"]), "urban_missing": 0.0,
        "has_phone": float(profile["has_phone"]), "has_phone_missing": 0.0,
        "internet": float(profile["internet"]), "internet_missing": 0.0,
        "age10": age10, "age10_sq": age10 ** 2,
    }
    for k in (2, 3):
        t[f"educ_{k}"] = float(profile["educ"] == k)
    for k in (2, 3, 4, 5):
        t[f"inc_q{k}"] = float(profile["inc_q"] == k)
    return t


FACTOR_GROUPS = {
    "Gender": ["female"], "Age": ["age10", "age10_sq"], "Education": ["educ_2", "educ_3"],
    "Income level": ["inc_q2", "inc_q3", "inc_q4", "inc_q5"], "Works / in workforce": ["in_workforce"],
    "Lives in urban area": ["urban"], "Owns a mobile phone": ["has_phone"], "Uses the internet": ["internet"],
}


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def inclusion_score(profile):
    """Probability of owning a formal account, plus each factor's contribution (log-odds)."""
    t = _terms(profile)
    coef = MODEL["coef"]
    econ = MODEL["economy_coef"].get(profile["economy"], 0.0)
    z = MODEL["intercept"] + econ + sum(coef[k] * v for k, v in t.items())
    contributions = {name: sum(coef[k] * t[k] for k in keys) for name, keys in FACTOR_GROUPS.items()}
    contributions["Country context"] = econ - _mean_economy_effect()
    return sigmoid(z), contributions


def _mean_economy_effect():
    v = list(MODEL["economy_coef"].values())
    return sum(v) / len(v)


def green_score(checked):
    """Share of green practices adopted (0-1)."""
    return sum(bool(checked.get(k)) for k in GREEN_PRACTICES) / len(GREEN_PRACTICES)


def quadrant(p_inclusion, g, inc_cut=0.5, green_cut=0.5):
    hi_i, hi_g = p_inclusion >= inc_cut, g >= green_cut
    if hi_i and hi_g:
        return "Green champion"
    if hi_i:
        return "Bankable, needs a green nudge"
    if hi_g:
        return "Hidden green opportunity"
    return "Long-term development"


RECOMMENDATIONS = {
    "Green champion": {
        "color": "#2d6a4f",
        "summary": "Likely to qualify for finance and already practising sustainability.",
        "products": ["Green working-capital loan at a preferential rate",
                     "Larger credit limit tied to verified green practices",
                     "Showcase as a reference customer / green supplier network"],
    },
    "Bankable, needs a green nudge": {
        "color": "#457b9d",
        "summary": "Likely to qualify for finance, but few sustainable practices yet.",
        "products": ["Asset finance for solar or energy-efficient equipment (pay from savings)",
                     "Interest-rate discount for each green practice adopted",
                     "Energy-use tracking built into the business banking app"],
    },
    "Hidden green opportunity": {
        "color": "#e76f51",
        "summary": "Sustainable practices but unlikely to be served by formal finance: the priority segment.",
        "products": ["Mobile-money account + savings wallet with simplified KYC",
                     "Small green microloan scored on alternative data (mobile money, utility payments)",
                     "Pay-as-you-go solar or clean-cooking finance"],
    },
    "Long-term development": {
        "color": "#6c757d",
        "summary": "Unlikely to qualify yet and few sustainable practices.",
        "products": ["Basic digital account and financial-literacy onboarding",
                     "Group/cooperative savings product",
                     "Bundled advice on low-cost efficiency savings (lighting, waste)"],
    },
}
