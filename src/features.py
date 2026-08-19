"""
Feature engineering for the credit-scoring model.

The single most important idea in this file: **credit risk lives in ratios, not
in levels.** A $40,000 debt means nothing on its own -- it is prudent on a
$300,000 income and catastrophic on a $25,000 one. Tree models can in principle
discover a ratio by splitting repeatedly on both columns, but they need a lot of
data and a lot of depth to approximate a smooth division. Handing them the ratio
directly is cheaper, more accurate and far more interpretable.

Everything here is implemented as a scikit-learn transformer so it lives *inside*
the Pipeline. That matters: if you engineer features in a notebook before
splitting, any statistic computed over the whole dataset (a mean, a median, a
category frequency) leaks test information into training and your cross-validated
score becomes a lie. Inside a Pipeline, `fit` only ever sees the training fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORICAL_COLS

EPS = 1.0  # guards every denominator; 1 currency-unit / 1 month is harmless


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain ratios and flags to the raw application frame.

    Stateless by design (`fit` learns nothing), which means it cannot leak --
    but it is still written as a transformer so it can be composed into a
    Pipeline and pickled with the model.
    """

    #: names of the columns this transformer appends
    ENGINEERED = [
        "debt_to_income",
        "payment_to_income",
        "credit_utilisation",
        "loan_to_income",
        "monthly_loan_payment",
        "total_payment_burden",
        "available_credit",
        "delinquency_rate",
        "severe_delinquency_share",
        "inquiries_per_account",
        "credit_age_ratio",
        "income_per_dependent",
        "log_annual_income",
        "log_total_debt",
        "log_loan_amount",
        "high_utilisation_flag",
        "no_delinquency_flag",
        "thin_file_flag",
        "util_x_dti",
    ]

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        income = df["annual_income"].astype(float)
        debt = df["total_debt"].astype(float)
        limit = df["revolving_limit"].astype(float)
        balance = df["revolving_balance"].astype(float)
        loan = df["loan_amount"].astype(float)
        term_years = df["loan_term_months"].astype(float) / 12.0

        # --- Affordability ratios -----------------------------------------
        df["debt_to_income"] = debt / (income + EPS)
        df["payment_to_income"] = (df["monthly_debt_payment"] * 12) / (income + EPS)
        df["loan_to_income"] = loan / (income + EPS)

        # Amortised payment on the new loan (simple, interest-inclusive
        # approximation -- good enough as a feature, and transparent).
        rate = df["interest_rate"].astype(float) / 100.0
        df["monthly_loan_payment"] = (loan * (1 + rate * term_years)) / (
            df["loan_term_months"].astype(float) + EPS
        )
        df["total_payment_burden"] = (
            (df["monthly_debt_payment"] + df["monthly_loan_payment"]) * 12
        ) / (income + EPS)

        # --- Revolving credit behaviour -----------------------------------
        df["credit_utilisation"] = balance / (limit + EPS)
        df["available_credit"] = limit - balance
        df["high_utilisation_flag"] = (df["credit_utilisation"] > 0.80).astype(int)

        # --- Payment history ----------------------------------------------
        history = df["credit_history_years"].astype(float)
        df["delinquency_rate"] = df["num_late_30d_2y"] / (history + EPS)
        df["severe_delinquency_share"] = df["num_late_90d_2y"] / (
            df["num_late_30d_2y"] + EPS
        )
        # Informative missingness: a NaN in `months_since_last_delinquency`
        # means "never been late", which is the single best thing a file can
        # say. We capture it as an explicit flag *before* imputation destroys it.
        df["no_delinquency_flag"] = (
            df["months_since_last_delinquency"].isna().astype(int)
        )

        # --- Credit-file depth ---------------------------------------------
        df["inquiries_per_account"] = df["num_credit_inquiries_6m"] / (
            df["num_open_accounts"].astype(float) + EPS
        )
        df["credit_age_ratio"] = history / (df["age"].astype(float) - 17 + EPS)
        df["thin_file_flag"] = (
            (history < 2) | (df["num_open_accounts"].astype(float) < 2)
        ).astype(int)

        # --- Household strain -----------------------------------------------
        df["income_per_dependent"] = income / (df["num_dependents"].astype(float) + 1)

        # --- Log transforms --------------------------------------------------
        # Money columns are lognormal. Logging them makes the relationship with
        # the log-odds roughly linear, which is exactly what logistic regression
        # wants. Trees are invariant to monotone transforms, so this costs them
        # nothing.
        df["log_annual_income"] = np.log1p(income.clip(lower=0))
        df["log_total_debt"] = np.log1p(debt.clip(lower=0))
        df["log_loan_amount"] = np.log1p(loan.clip(lower=0))

        # --- Explicit interaction --------------------------------------------
        # Leverage and utilisation are individually risky and jointly toxic.
        # Giving a linear model the product lets it express a curvature it
        # otherwise cannot represent.
        df["util_x_dti"] = df["credit_utilisation"].clip(0, 1.5) * df[
            "debt_to_income"
        ].clip(0, 2.5)

        # Ratios built on imputed-away NaNs can go infinite; clean up once.
        df = df.replace([np.inf, -np.inf], np.nan)
        return df

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else list(
            self.feature_names_in_
        )
        return np.asarray(base + self.ENGINEERED, dtype=object)


def build_preprocessor(numeric_cols, categorical_cols, scale: bool) -> ColumnTransformer:
    """Impute + (optionally) scale numerics, impute + one-hot categoricals.

    `scale` is True for distance/gradient-based learners (logistic regression)
    and False for trees, which are invariant to monotone rescaling. Keeping it a
    flag rather than always scaling makes the tree models' feature importances
    readable in original units.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def engineered_column_lists(sample_df: pd.DataFrame):
    """Run the engineer once on a sample to learn the post-engineering schema."""
    out = CreditFeatureEngineer().fit(sample_df).transform(sample_df)
    numeric = [c for c in out.columns if c not in CATEGORICAL_COLS]
    return numeric, list(CATEGORICAL_COLS)
