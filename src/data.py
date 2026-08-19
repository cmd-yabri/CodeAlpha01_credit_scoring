"""
Credit-scoring dataset generation.

Why synthetic data?
-------------------
This project runs fully offline (no downloads). Rather than ship a toy CSV with
no structure, we *simulate* a loan book from an explicit generative model that
mirrors how real credit bureau data behaves:

  * heavy-tailed income,
  * debt that is anchored to income (people borrow relative to what they earn),
  * a latent, unobserved "financial discipline" trait that drives BOTH the
    observable behaviour (late payments, utilisation) and the eventual default,
  * missing values that are *not* missing at random (thin-file applicants),
  * a realistic ~12% default base rate (class imbalance).

Because we wrote the data-generating process (DGP) ourselves, we know the
ground-truth signal. That makes this an unusually good teaching dataset: when a
model recovers the DGP's drivers we can verify it is learning the right thing,
and when it over-fits we can see exactly what it invented.

The public entry point is `generate_credit_data(n, seed)`, which returns a raw
`pandas.DataFrame` with the columns a bank would actually have on file --
deliberately *before* any feature engineering, so the engineering step in
`features.py` has real work to do.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column groups, exported so the rest of the project has a single source of truth
# ---------------------------------------------------------------------------

TARGET = "default_12m"

NUMERIC_COLS = [
    "age",
    "annual_income",
    "employment_years",
    "num_dependents",
    "total_debt",
    "monthly_debt_payment",
    "revolving_balance",
    "revolving_limit",
    "num_open_accounts",
    "num_credit_inquiries_6m",
    "months_since_last_delinquency",
    "num_late_30d_2y",
    "num_late_90d_2y",
    "credit_history_years",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
]

CATEGORICAL_COLS = [
    "home_ownership",
    "employment_type",
    "loan_purpose",
    "region",
]

ALL_FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _softclip(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(x, lo, hi)


# ---------------------------------------------------------------------------
# The generative model
# ---------------------------------------------------------------------------


def generate_credit_data(n: int = 12_000, seed: int = 42) -> pd.DataFrame:
    """Simulate `n` loan applications with a known default-generating process.

    Returns a DataFrame of raw application + bureau fields plus the binary
    target `default_12m` (1 = defaulted within 12 months of origination).
    """
    rng = np.random.default_rng(seed)

    # -- 1. Latent trait ---------------------------------------------------
    # `discipline` is the applicant's unobservable propensity to repay. It is
    # the confounder that makes credit scoring work at all: we never see it,
    # but it leaves fingerprints all over the bureau file.
    discipline = rng.normal(0.0, 1.0, n)

    # -- 2. Demographics ---------------------------------------------------
    age = _softclip(rng.gamma(shape=9.0, scale=4.0, size=n) + 18, 18, 85).round()

    # Income: lognormal (right-skewed, as real income is), nudged upward by age
    # (experience premium) and slightly by discipline (steadier careers).
    log_income = (
        10.35
        + 0.020 * (age - 40)
        - 0.00018 * (age - 40) ** 2      # earnings peak in the 50s then decline
        + 0.12 * discipline
        + rng.normal(0, 0.45, n)
    )
    annual_income = _softclip(np.exp(log_income), 9_000, 900_000).round(-2)

    employment_years = _softclip(
        rng.gamma(2.2, 3.0, n) * (0.5 + 0.5 * (age - 18) / 50), 0, age - 17
    ).round(1)

    num_dependents = rng.poisson(0.9 * _sigmoid((age - 30) / 8), n).clip(0, 6)

    employment_type = rng.choice(
        ["salaried", "self_employed", "contract", "retired", "unemployed"],
        size=n,
        p=[0.55, 0.18, 0.14, 0.09, 0.04],
    )
    # Retirees are older; unemployment correlates with low discipline. Fix up a
    # few inconsistent draws so the categorical column is not pure noise.
    employment_type = np.where((age > 66) & (rng.random(n) < 0.6), "retired", employment_type)
    employment_type = np.where(
        (discipline < -1.5) & (rng.random(n) < 0.25), "unemployed", employment_type
    )

    region = rng.choice(["north", "south", "east", "west", "central"], n,
                        p=[0.22, 0.25, 0.18, 0.20, 0.15])

    # -- 3. Credit history -------------------------------------------------
    credit_history_years = _softclip(
        (age - 18) * rng.beta(5, 2, n), 0, 60
    ).round(1)

    num_open_accounts = rng.poisson(
        3.5 + 0.06 * credit_history_years + 0.4 * (annual_income > 80_000)
    ).clip(0, 30)

    # Utilisation is one of the strongest real-world predictors. Low-discipline
    # applicants run their cards hot.
    revolving_limit = _softclip(
        annual_income * rng.beta(2.0, 5.0, n) * 1.6 + 500, 500, 250_000
    ).round(-2)
    utilisation_latent = _sigmoid(-0.85 * discipline + rng.normal(0, 0.7, n))
    revolving_balance = (revolving_limit * _softclip(utilisation_latent, 0, 1.35)).round(-1)

    # Delinquency counts: negative-binomial-ish, driven by (lack of) discipline.
    late30_rate = np.exp(-0.6 - 1.05 * discipline)
    num_late_30d_2y = rng.poisson(late30_rate).clip(0, 20)
    num_late_90d_2y = rng.binomial(num_late_30d_2y, 0.28)

    # Months since last delinquency: NaN when the applicant has never been late.
    # This is *informative* missingness -- a NaN here is good news, and a naive
    # median-impute throws that information away. `features.py` adds a missing
    # indicator to keep it.
    ever_late = num_late_30d_2y > 0
    months_since_last_delinquency = np.where(
        ever_late,
        _softclip(rng.exponential(18, n), 0, 120).round(),
        np.nan,
    )

    num_credit_inquiries_6m = rng.poisson(
        np.exp(-0.2 - 0.45 * discipline)
    ).clip(0, 15)

    # -- 4. Existing debt --------------------------------------------------
    # Debt is anchored to income; the *ratio* is what matters, which is why
    # feature engineering (DTI) beats the raw columns.
    debt_to_income_latent = _softclip(
        rng.gamma(2.4, 0.16, n) - 0.10 * discipline, 0.01, 3.0
    )
    total_debt = (annual_income * debt_to_income_latent).round(-2)
    monthly_debt_payment = (total_debt * rng.uniform(0.015, 0.035, n)).round(2)

    home_ownership = rng.choice(["rent", "mortgage", "own"], n, p=[0.42, 0.41, 0.17])
    home_ownership = np.where(
        (annual_income > 120_000) & (rng.random(n) < 0.45), "own", home_ownership
    )

    # -- 5. The loan being applied for ------------------------------------
    loan_purpose = rng.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "medical",
         "small_business", "car", "other"],
        n,
        p=[0.34, 0.22, 0.12, 0.07, 0.06, 0.11, 0.08],
    )
    loan_amount = _softclip(
        annual_income * rng.beta(2.0, 6.0, n) * 1.1 + 1_000, 1_000, 200_000
    ).round(-2)
    loan_term_months = rng.choice([12, 24, 36, 48, 60, 72], n,
                                  p=[0.08, 0.14, 0.34, 0.18, 0.18, 0.08])

    # Risk-based pricing: the lender already charges more to riskier applicants.
    # This makes `interest_rate` a *leaky-ish* feature -- it encodes the
    # incumbent scorecard's opinion. We keep it (real datasets have it) and
    # discuss it in the README.
    risk_proxy = (
        0.55 * num_late_30d_2y
        + 2.0 * debt_to_income_latent
        + 1.5 * utilisation_latent
        - 0.30 * discipline
    )
    interest_rate = _softclip(
        5.5 + 1.15 * risk_proxy + rng.normal(0, 1.1, n), 3.0, 31.0
    ).round(2)

    # -- 6. The target -----------------------------------------------------
    dti = total_debt / annual_income
    payment_burden = (monthly_debt_payment * 12 + loan_amount / (loan_term_months / 12)) / annual_income
    utilisation = revolving_balance / np.maximum(revolving_limit, 1)

    logit = (
        -4.15                                   # intercept -> ~12% base rate
        + 1.35 * _softclip(dti, 0, 2.5)
        + 1.10 * _softclip(payment_burden, 0, 3.0)
        + 1.25 * _softclip(utilisation, 0, 1.5)
        + 0.28 * num_late_30d_2y
        + 0.42 * num_late_90d_2y
        + 0.16 * num_credit_inquiries_6m
        - 0.55 * discipline                     # residual unobserved risk
        - 0.030 * credit_history_years
        - 0.018 * employment_years
        - 0.35 * (np.asarray(home_ownership) == "own")
        + 0.45 * (np.asarray(employment_type) == "unemployed")
        + 0.22 * (np.asarray(employment_type) == "self_employed")
        + 0.30 * (np.asarray(loan_purpose) == "small_business")
        + 0.006 * (loan_term_months - 36)
        - 0.35 * np.log1p(annual_income / 50_000)
        # A genuine non-linear interaction: high utilisation is far more
        # dangerous when the applicant is also highly levered. Linear models
        # cannot express this; trees can. This is why the model comparison in
        # this project is interesting rather than a foregone conclusion.
        + 1.30 * _softclip(utilisation, 0, 1.5) * _softclip(dti, 0, 2.5)
        + rng.normal(0, 0.35, n)                # irreducible noise (Bayes error)
    )
    p_default = _sigmoid(logit)
    default_12m = rng.binomial(1, p_default)

    df = pd.DataFrame(
        {
            "age": age.astype(int),
            "annual_income": annual_income,
            "employment_years": employment_years,
            "num_dependents": num_dependents.astype(int),
            "total_debt": total_debt,
            "monthly_debt_payment": monthly_debt_payment,
            "revolving_balance": revolving_balance,
            "revolving_limit": revolving_limit,
            "num_open_accounts": num_open_accounts.astype(int),
            "num_credit_inquiries_6m": num_credit_inquiries_6m.astype(int),
            "months_since_last_delinquency": months_since_last_delinquency,
            "num_late_30d_2y": num_late_30d_2y.astype(int),
            "num_late_90d_2y": num_late_90d_2y.astype(int),
            "credit_history_years": credit_history_years,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term_months.astype(int),
            "interest_rate": interest_rate,
            "home_ownership": home_ownership,
            "employment_type": employment_type,
            "loan_purpose": loan_purpose,
            "region": region,
            TARGET: default_12m.astype(int),
        }
    )

    # -- 7. Realistic data-quality damage ---------------------------------
    # Real application data is dirty. We punch holes in a few columns so the
    # pipeline has to handle imputation instead of pretending the world is tidy.
    for col, rate in [
        ("employment_years", 0.04),
        ("annual_income", 0.015),
        ("num_open_accounts", 0.02),
    ]:
        mask = rng.random(n) < rate
        df.loc[mask, col] = np.nan

    return df


def train_test_split_frame(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Stratified split kept in one place so every script splits identically."""
    from sklearn.model_selection import train_test_split

    X = df[ALL_FEATURE_COLS].copy()
    y = df[TARGET].copy()
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


if __name__ == "__main__":  # quick smoke test
    d = generate_credit_data(2000, seed=0)
    print(d.shape)
    print(d[TARGET].mean().round(4), "default rate")
    print(d.isna().sum()[lambda s: s > 0])
