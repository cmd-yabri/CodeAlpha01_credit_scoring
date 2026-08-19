"""
Score new applicants with the trained model.

Run:
    python src/predict.py                      # scores three built-in demo profiles
    python src/predict.py --csv new_apps.csv   # scores a file of applications

This is the piece students most often skip, and it is where models go to die in
production. Two things it demonstrates:

1. **The Pipeline is the model.** Because feature engineering, imputation,
   encoding and scaling all live inside the pickled Pipeline, scoring a new
   applicant is one call on a raw DataFrame. There is no "remember to also
   log-transform income" step to forget. Training/serving skew -- where the
   preprocessing at inference time silently differs from training -- is the
   single most common cause of a model that "worked in the notebook".

2. **Probability -> score -> decision.** Banks do not show customers a
   probability; they show a score on a familiar scale. We map the log-odds onto
   a classic FICO-style scale with a points-to-double-the-odds (PDO) transform,
   then apply the cost-optimal cut-off learned during training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

MODEL_PATH = ROOT / "artifacts" / "credit_model.joblib"

# Scorecard calibration constants (industry convention).
BASE_SCORE = 600      # the score assigned at BASE_ODDS
BASE_ODDS = 19.0      # 19:1 good:bad at the base score
PDO = 50              # every 50 points doubles the good:bad odds


def probability_to_score(p_default: np.ndarray) -> np.ndarray:
    """Map P(default) onto a 300-850 style scorecard.

    score = offset + factor * ln(odds_good_to_bad)

    Higher score = safer. The transform is monotone, so it changes nothing about
    the ranking -- it exists purely so a human can read it.
    """
    p = np.clip(np.asarray(p_default, dtype=float), 1e-6, 1 - 1e-6)
    odds_good = (1 - p) / p
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    return np.clip(offset + factor * np.log(odds_good), 300, 850).round().astype(int)


def risk_band(score: int) -> str:
    if score >= 720:
        return "A - prime"
    if score >= 660:
        return "B - near prime"
    if score >= 600:
        return "C - subprime"
    if score >= 540:
        return "D - deep subprime"
    return "E - decline"


def demo_applicants() -> pd.DataFrame:
    """Three hand-built profiles that make the model's behaviour legible."""
    rows = [
        {   # Textbook prime borrower
            "profile": "prime",
            "age": 44, "annual_income": 118_000, "employment_years": 14.0,
            "num_dependents": 2, "total_debt": 21_000, "monthly_debt_payment": 480.0,
            "revolving_balance": 2_100, "revolving_limit": 42_000,
            "num_open_accounts": 8, "num_credit_inquiries_6m": 0,
            "months_since_last_delinquency": np.nan, "num_late_30d_2y": 0,
            "num_late_90d_2y": 0, "credit_history_years": 21.0,
            "loan_amount": 15_000, "loan_term_months": 36, "interest_rate": 6.2,
            "home_ownership": "own", "employment_type": "salaried",
            "loan_purpose": "home_improvement", "region": "north",
        },
        {   # Middle of the pack -- the applicants the threshold actually decides
            "profile": "borderline",
            "age": 31, "annual_income": 52_000, "employment_years": 3.0,
            "num_dependents": 1, "total_debt": 31_000, "monthly_debt_payment": 720.0,
            "revolving_balance": 8_900, "revolving_limit": 14_000,
            "num_open_accounts": 5, "num_credit_inquiries_6m": 2,
            "months_since_last_delinquency": 22.0, "num_late_30d_2y": 1,
            "num_late_90d_2y": 0, "credit_history_years": 8.0,
            "loan_amount": 18_000, "loan_term_months": 60, "interest_rate": 14.5,
            "home_ownership": "rent", "employment_type": "contract",
            "loan_purpose": "debt_consolidation", "region": "south",
        },
        {   # High risk: maxed cards, recent delinquencies, thin income
            "profile": "high risk",
            "age": 26, "annual_income": 28_000, "employment_years": 0.8,
            "num_dependents": 2, "total_debt": 34_000, "monthly_debt_payment": 910.0,
            "revolving_balance": 11_600, "revolving_limit": 12_000,
            "num_open_accounts": 3, "num_credit_inquiries_6m": 6,
            "months_since_last_delinquency": 2.0, "num_late_30d_2y": 5,
            "num_late_90d_2y": 2, "credit_history_years": 3.0,
            "loan_amount": 20_000, "loan_term_months": 72, "interest_rate": 26.9,
            "home_ownership": "rent", "employment_type": "self_employed",
            "loan_purpose": "small_business", "region": "west",
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Score credit applications")
    ap.add_argument("--csv", type=str, default=None,
                    help="CSV of raw applications; defaults to built-in demo profiles")
    ap.add_argument("--policy", choices=["default", "best_f1", "min_cost"],
                    default="min_cost", help="which learned threshold to apply")
    args = ap.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit(f"No trained model at {MODEL_PATH}. Run `python src/train.py` first.")

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    threshold = {
        "default": bundle["threshold_default"],
        "best_f1": bundle["threshold_best_f1"],
        "min_cost": bundle["threshold_min_cost"],
    }[args.policy]

    if args.csv:
        raw = pd.read_csv(args.csv)
        labels = raw.get("profile", pd.Series([f"row {i}" for i in range(len(raw))]))
    else:
        raw = demo_applicants()
        labels = raw["profile"]

    X = raw[bundle["feature_columns"]]
    p = model.predict_proba(X)[:, 1]
    scores = probability_to_score(p)

    out = pd.DataFrame({
        "applicant": labels.to_numpy(),
        "P(default)": p.round(4),
        "score": scores,
        "band": [risk_band(s) for s in scores],
        "decision": np.where(p >= threshold, "DECLINE", "APPROVE"),
    })

    print("=" * 74)
    print(f"Model    : {bundle['model_name']}")
    print(f"Policy   : {args.policy}  ->  decline if P(default) >= {threshold:.3f}")
    print(f"Portfolio base rate seen in training: {bundle['train_base_rate']:.2%}")
    print("=" * 74)
    print(out.to_string(index=False))
    print("=" * 74)
    print("Reading the output: `score` is a monotone re-expression of `P(default)`")
    print(f"({PDO} points doubles the good:bad odds, {BASE_SCORE} = {BASE_ODDS:.0f}:1).")
    print("The DECISION comes from the cost-optimised threshold, not from 0.50.")

    if args.csv:
        dest = Path(args.csv).with_suffix(".scored.csv")
        out.to_csv(dest, index=False)
        print(f"\nWritten -> {dest}")


if __name__ == "__main__":
    main()
