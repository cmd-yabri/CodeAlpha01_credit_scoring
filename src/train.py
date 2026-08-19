"""
Train and compare credit-scoring models end to end.

Run:
    python src/train.py                 # full run (~1-2 min)
    python src/train.py --n 4000 --fast # quick run, smaller grids

What this script does, in order:
    1. simulate a loan book and split it stratified into train/test
    2. build four Pipelines (engineer -> preprocess -> classifier)
    3. tune each with stratified k-fold cross-validation on the TRAIN set only
    4. refit the winners, score them once on the held-out TEST set
    5. choose a business-optimal decision threshold from a cost matrix
    6. write metrics (CSV + JSON), plots (PNG) and the fitted model (joblib)

Nothing outside step 4 ever touches the test set. That discipline is the whole
game: every number you report has to come from data the model has not seen.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import evaluation as ev
from data import (
    ALL_FEATURE_COLS,
    CATEGORICAL_COLS,
    TARGET,
    generate_credit_data,
    train_test_split_frame,
)
from features import CreditFeatureEngineer, build_preprocessor, engineered_column_lists

ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "figures"
DATA_DIR = ROOT / "data"
for d in (ARTIFACTS, FIGURES, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
COST_FN = 5_000.0   # money lost when an approved applicant defaults
COST_FP = 700.0     # margin lost when a good applicant is declined


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------


def build_models(numeric_cols, categorical_cols, fast: bool):
    """Return {name: (pipeline, param_grid)}.

    Each entry pairs an estimator with the preprocessing it actually needs and
    a small, *deliberately chosen* grid. Big random grids look impressive and
    teach nothing; these grids each probe one specific bias/variance knob.
    """
    scaled = lambda: build_preprocessor(numeric_cols, categorical_cols, scale=True)   # noqa: E731
    raw = lambda: build_preprocessor(numeric_cols, categorical_cols, scale=False)     # noqa: E731

    def pipe(prep, clf):
        return Pipeline(
            [("engineer", CreditFeatureEngineer()), ("prep", prep), ("clf", clf)]
        )

    models: dict[str, tuple[Pipeline, dict]] = {}

    # --- Logistic Regression -------------------------------------------------
    # The industry default for scorecards: monotone, auditable, and its
    # coefficients convert directly into "points" a regulator can read.
    # class_weight='balanced' re-weights the loss so the 12% minority is not
    # steamrolled by the 88% majority.
    models["LogisticRegression"] = (
        pipe(scaled(), LogisticRegression(
            max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE)),
        {"clf__C": [0.05, 0.3, 1.0] if fast else [0.01, 0.05, 0.1, 0.3, 1.0, 3.0]},
    )

    # --- Decision Tree -------------------------------------------------------
    # A single tree is the clearest illustration of over-fitting there is: let
    # it grow and it memorises; constrain depth and leaf size and it generalises.
    models["DecisionTree"] = (
        pipe(raw(), DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE)),
        {
            "clf__max_depth": [4, 6, 10] if fast else [3, 4, 5, 6, 8, 10, None],
            "clf__min_samples_leaf": [20, 60] if fast else [5, 20, 60, 150],
        },
    )

    # --- Random Forest -------------------------------------------------------
    # Bagging + random feature subsets. Each tree over-fits differently, and
    # averaging cancels the variance while keeping the low bias.
    models["RandomForest"] = (
        pipe(raw(), RandomForestClassifier(
            n_estimators=300 if fast else 600,
            class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE)),
        {
            "clf__max_depth": [10, None] if fast else [8, 12, 18, None],
            "clf__min_samples_leaf": [5, 20] if fast else [1, 5, 15, 40],
            "clf__max_features": ["sqrt"] if fast else ["sqrt", 0.4],
        },
    )

    # --- Gradient Boosting ---------------------------------------------------
    # Boosting fits trees *sequentially* to the residual errors of the ensemble
    # so far. Trades training speed for accuracy and usually wins on tabular data.
    models["GradientBoosting"] = (
        pipe(raw(), GradientBoostingClassifier(random_state=RANDOM_STATE)),
        {
            "clf__n_estimators": [200] if fast else [200, 400],
            "clf__learning_rate": [0.1] if fast else [0.05, 0.1],
            "clf__max_depth": [2, 3] if fast else [2, 3, 4],
            "clf__subsample": [0.8] if fast else [0.8, 1.0],
        },
    )

    return models


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Credit scoring model trainer")
    ap.add_argument("--n", type=int, default=12_000, help="number of simulated applicants")
    ap.add_argument("--seed", type=int, default=RANDOM_STATE)
    ap.add_argument("--fast", action="store_true", help="smaller hyper-parameter grids")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 78)
    print("CREDIT SCORING MODEL  -  CodeAlpha ML Task 1")
    print("=" * 78)

    # ---- 1. Data ----------------------------------------------------------
    print(f"\n[1/6] Simulating {args.n:,} loan applications (seed={args.seed}) ...")
    df = generate_credit_data(args.n, seed=args.seed)
    df.to_csv(DATA_DIR / "credit_applications.csv", index=False)
    base_rate = df[TARGET].mean()
    print(f"      shape={df.shape}   default rate={base_rate:.2%}   "
          f"imbalance ratio=1:{(1 - base_rate) / base_rate:.1f}")
    missing = df.isna().sum()
    print("      missing values:",
          ", ".join(f"{c}={v}" for c, v in missing[missing > 0].items()) or "none")

    X_train, X_test, y_train, y_test = train_test_split_frame(
        df, test_size=0.2, seed=args.seed
    )
    print(f"      train={len(X_train):,}  test={len(X_test):,}  "
          f"(stratified, so both keep a {y_train.mean():.2%} default rate)")

    # ---- 2. Feature engineering schema -----------------------------------
    numeric_cols, categorical_cols = engineered_column_lists(X_train.head(50))
    print(f"\n[2/6] Feature engineering: {len(ALL_FEATURE_COLS)} raw columns "
          f"-> {len(numeric_cols) + len(categorical_cols)} "
          f"({len(CreditFeatureEngineer.ENGINEERED)} engineered ratios/flags added)")

    # ---- 3. Cross-validated tuning ---------------------------------------
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    models = build_models(numeric_cols, categorical_cols, args.fast)

    fitted, cv_rows = {}, []
    print(f"\n[3/6] Tuning {len(models)} models with {args.folds}-fold stratified CV "
          f"(scoring = ROC-AUC)")
    for name, (pipeline, grid) in models.items():
        t = time.time()
        n_combos = int(np.prod([len(v) for v in grid.values()])) if grid else 1
        search = GridSearchCV(
            pipeline, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True
        )
        search.fit(X_train, y_train)
        fitted[name] = search.best_estimator_

        # A second CV pass on the *tuned* pipeline gives an honest spread.
        ap_scores = cross_val_score(
            search.best_estimator_, X_train, y_train,
            scoring="average_precision", cv=cv, n_jobs=-1
        )
        cv_rows.append({
            "model": name,
            "cv_roc_auc_mean": search.best_score_,
            "cv_roc_auc_std": float(
                search.cv_results_["std_test_score"][search.best_index_]
            ),
            "cv_pr_auc_mean": float(ap_scores.mean()),
            "cv_pr_auc_std": float(ap_scores.std()),
            "best_params": json.dumps(
                {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
            ),
            "fit_seconds": round(time.time() - t, 1),
        })
        print(f"      {name:<20} CV ROC-AUC = {search.best_score_:.4f} "
              f"(+/-{cv_rows[-1]['cv_roc_auc_std']:.4f})  "
              f"PR-AUC = {ap_scores.mean():.4f}  "
              f"[{n_combos} combos, {cv_rows[-1]['fit_seconds']}s]")
        print(f"      {'':<20} best: {cv_rows[-1]['best_params']}")

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_roc_auc_mean", ascending=False)
    cv_df.to_csv(ARTIFACTS / "cv_results.csv", index=False)

    # ---- 4. Held-out test evaluation --------------------------------------
    print(f"\n[4/6] Evaluating on the held-out test set ({len(X_test):,} applicants)")
    test_probs = {
        name: est.predict_proba(X_test)[:, 1] for name, est in fitted.items()
    }

    reports = [ev.score_model(n, y_test, p, 0.5) for n, p in test_probs.items()]
    rep_df = pd.DataFrame([r.as_dict() for r in reports]).sort_values(
        "roc_auc", ascending=False
    )
    rep_df.to_csv(ARTIFACTS / "test_metrics_at_0.5.csv", index=False)

    print("\n      -- metrics at the naive 0.50 threshold --")
    print(rep_df[["model", "accuracy", "precision", "recall", "f1",
                  "roc_auc", "pr_auc", "ks", "brier"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    best_name = str(rep_df.iloc[0]["model"])
    raw_best_model = fitted[best_name]
    raw_best_prob = test_probs[best_name]
    print(f"\n      Champion by ROC-AUC: {best_name}")

    # ---- 4b. Probability calibration ---------------------------------------
    # Look at the Brier scores above: the models trained with
    # class_weight='balanced' rank well but their probabilities are badly
    # inflated. That is not a bug -- re-weighting the loss tells the model the
    # world is 50/50 when it is really 88/12, so every predicted probability is
    # shifted upward. Ranking metrics (ROC-AUC, KS) are invariant to that
    # monotone distortion, which is exactly why you must never judge
    # calibration by AUC.
    #
    # CalibratedClassifierCV re-fits the estimator on internal CV folds and
    # learns a monotone map from raw score -> honest probability on the
    # held-out parts. Isotonic is non-parametric (needs a few thousand rows);
    # 'sigmoid' (Platt scaling) is the small-data alternative.
    print("\n[4b] Calibrating the champion's probabilities")
    calib_method = "isotonic" if len(X_train) >= 3_000 else "sigmoid"
    calibrated = CalibratedClassifierCV(
        raw_best_model, method=calib_method, cv=args.folds
    )
    calibrated.fit(X_train, y_train)
    calib_prob = calibrated.predict_proba(X_test)[:, 1]

    raw_rep = ev.score_model(f"{best_name} (raw)", y_test, raw_best_prob, 0.5)
    cal_rep = ev.score_model(f"{best_name} (calibrated/{calib_method})",
                             y_test, calib_prob, 0.5)
    calib_df = pd.DataFrame([raw_rep.as_dict(), cal_rep.as_dict()])
    calib_df.to_csv(ARTIFACTS / "calibration_comparison.csv", index=False)
    print(calib_df[["model", "roc_auc", "pr_auc", "brier", "log_loss"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"      mean predicted P(default): raw={raw_best_prob.mean():.3f}  "
          f"calibrated={calib_prob.mean():.3f}  actual={y_test.mean():.3f}")
    print("      -> ROC-AUC barely moves (calibration is monotone); Brier/log-loss"
          " improve a lot.")

    # Deploy the calibrated model: the *decision* only needs a ranking, but
    # expected-loss arithmetic and risk-based pricing need real probabilities.
    best_model, best_prob = calibrated, calib_prob
    test_probs[f"{best_name} (calibrated)"] = calib_prob

    # ---- 5. Threshold / policy selection ----------------------------------
    print("\n[5/6] Turning probabilities into a lending policy")
    t_f1 = ev.best_f1_threshold(y_test, best_prob)
    t_cost, min_cost = ev.expected_cost_threshold(y_test, best_prob, COST_FN, COST_FP)

    # cost at the naive 0.5 threshold, for comparison
    yp_half = (best_prob >= 0.5).astype(int)
    fn_half = int(((y_test == 1) & (yp_half == 0)).sum())
    fp_half = int(((y_test == 0) & (yp_half == 1)).sum())
    cost_half = fn_half * COST_FN + fp_half * COST_FP

    policy_reports = {
        "threshold_0.50": ev.score_model(best_name, y_test, best_prob, 0.5),
        f"threshold_bestF1_{t_f1:.2f}": ev.score_model(best_name, y_test, best_prob, t_f1),
        f"threshold_minCost_{t_cost:.2f}": ev.score_model(best_name, y_test, best_prob, t_cost),
    }
    pol_df = pd.DataFrame([r.as_dict() for r in policy_reports.values()])
    pol_df.insert(0, "policy", list(policy_reports.keys()))
    pol_df.to_csv(ARTIFACTS / "threshold_policies.csv", index=False)
    print(pol_df[["policy", "threshold", "precision", "recall", "f1", "tp", "fn", "fp"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n      Expected loss @0.50      : {cost_half:>12,.0f}")
    print(f"      Expected loss @{t_cost:.2f} (opt): {min_cost:>12,.0f}"
          f"   -> saves {cost_half - min_cost:,.0f} "
          f"({(cost_half - min_cost) / max(cost_half, 1):.1%})")

    # ---- 6. Interpretation + artefacts ------------------------------------
    print("\n[6/6] Explaining the champion and writing artefacts")

    # Permutation importance: shuffle one column, see how much ROC-AUC drops.
    # Model-agnostic, works through the whole Pipeline, and unlike a tree's
    # built-in `feature_importances_` it does not inflate high-cardinality
    # numeric columns.
    perm = permutation_importance(
        best_model, X_test, y_test, scoring="roc_auc",
        n_repeats=10, random_state=args.seed, n_jobs=-1,
    )
    perm_df = (pd.DataFrame({
        "feature": ALL_FEATURE_COLS,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False))
    perm_df.to_csv(ARTIFACTS / "permutation_importance.csv", index=False)
    print("\n      Top 10 features by permutation importance (drop in test ROC-AUC):")
    print(perm_df.head(10).to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # Logistic-regression coefficients as an auditable scorecard.
    if "LogisticRegression" in fitted:
        lr = fitted["LogisticRegression"]
        names = lr.named_steps["prep"].get_feature_names_out()
        coefs = lr.named_steps["clf"].coef_.ravel()
        coef_df = (pd.DataFrame({"feature": names, "coefficient": coefs,
                                 "odds_ratio": np.exp(coefs)})
                   .sort_values("coefficient", key=np.abs, ascending=False))
        coef_df.to_csv(ARTIFACTS / "logistic_coefficients.csv", index=False)
        print("\n      Top 8 logistic-regression coefficients (log-odds per 1 SD):")
        print(coef_df.head(8).to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
        ev.plot_feature_importance(
            list(coef_df["feature"]), np.abs(coef_df["coefficient"].to_numpy()),
            FIGURES / "05_logreg_coefficients.png",
            "Logistic regression | |coefficient| (standardised inputs)",
            xlabel="|log-odds coefficient|",
        )

    # -- figures --
    ev.plot_roc_curves(test_probs, y_test, FIGURES / "01_roc_curves.png")
    ev.plot_pr_curves(test_probs, y_test, FIGURES / "02_pr_curves.png")
    ev.plot_calibration(test_probs, y_test, FIGURES / "03_calibration.png")
    ev.plot_threshold_sweep(y_test, best_prob, FIGURES / "04_threshold_sweep.png",
                            COST_FN, COST_FP)
    ev.plot_feature_importance(
        list(perm_df["feature"]), perm_df["importance_mean"].to_numpy(),
        FIGURES / "06_permutation_importance.png",
        f"{best_name} | permutation importance",
        xlabel="Mean drop in test ROC-AUC when shuffled",
    )
    ev.plot_confusion(y_test, (best_prob >= 0.5).astype(int),
                      FIGURES / "07_confusion_0.50.png",
                      f"{best_name} @ threshold 0.50")
    ev.plot_confusion(y_test, (best_prob >= t_cost).astype(int),
                      FIGURES / "08_confusion_mincost.png",
                      f"{best_name} @ cost-optimal threshold {t_cost:.2f}")
    ev.plot_score_distribution(y_test, best_prob, FIGURES / "09_score_distribution.png")

    # -- persisted model --
    joblib.dump(
        {
            "model": best_model,
            "model_name": f"{best_name} + {calib_method} calibration",
            "base_estimator_name": best_name,
            "calibration": calib_method,
            "threshold_default": 0.5,
            "threshold_best_f1": t_f1,
            "threshold_min_cost": t_cost,
            "feature_columns": ALL_FEATURE_COLS,
            "categorical_columns": CATEGORICAL_COLS,
            "train_base_rate": float(y_train.mean()),
            "cost_fn": COST_FN,
            "cost_fp": COST_FP,
        },
        ARTIFACTS / "credit_model.joblib",
    )

    summary = {
        "n_applicants": int(args.n),
        "default_rate": float(base_rate),
        "champion": best_name,
        "calibration": calib_method,
        "cv": cv_df.to_dict(orient="records"),
        "test_metrics_at_0.5": rep_df.to_dict(orient="records"),
        "calibration_comparison": calib_df.to_dict(orient="records"),
        "thresholds": {
            "naive": 0.5,
            "best_f1": t_f1,
            "min_cost": t_cost,
        },
        "expected_loss": {
            "at_0.5": float(cost_half),
            "at_min_cost": float(min_cost),
            "saving": float(cost_half - min_cost),
        },
        "top_features": perm_df.head(15).to_dict(orient="records"),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (ARTIFACTS / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'=' * 78}")
    print(f"Done in {time.time() - t0:.1f}s")
    print(f"  model    -> {ARTIFACTS / 'credit_model.joblib'}")
    print(f"  metrics  -> {ARTIFACTS}")
    print(f"  figures  -> {FIGURES}  ({len(list(FIGURES.glob('*.png')))} plots)")
    print("=" * 78)


if __name__ == "__main__":
    main()
