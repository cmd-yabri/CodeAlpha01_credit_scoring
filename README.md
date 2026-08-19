# Project 1 — Credit Scoring Model

**CodeAlpha Machine Learning Internship · Task 1**
Predict an individual's creditworthiness from past financial data, using classification algorithms, and assess the model with Precision, Recall, F1-Score and ROC-AUC.

This README is written as a **lesson**, not just documentation. Each section explains what was built, *why* it was built that way, and the general principle you should carry to the next project. Every number quoted below comes from the actual run logged in `artifacts/train_log.txt`.

---

## Table of contents

1. [What this project does](#1-what-this-project-does)
2. [How to run it](#2-how-to-run-it)
3. [Repository layout](#3-repository-layout)
4. [The dataset — and why it is simulated](#4-the-dataset--and-why-it-is-simulated)
5. [Lesson 1: Feature engineering is where domain knowledge enters](#lesson-1-feature-engineering-is-where-domain-knowledge-enters)
6. [Lesson 2: Pipelines and the leakage you cannot see](#lesson-2-pipelines-and-the-leakage-you-cannot-see)
7. [Lesson 3: Class imbalance](#lesson-3-class-imbalance)
8. [Lesson 4: The four models, and what each one assumes](#lesson-4-the-four-models-and-what-each-one-assumes)
9. [Lesson 5: Cross-validation](#lesson-5-cross-validation)
10. [Lesson 6: Reading the metrics properly](#lesson-6-reading-the-metrics-properly)
11. [Lesson 7: Calibration — ranking is not probability](#lesson-7-calibration--ranking-is-not-probability)
12. [Lesson 8: A classifier is not a decision](#lesson-8-a-classifier-is-not-a-decision)
13. [Lesson 9: Explaining the model](#lesson-9-explaining-the-model)
14. [Results in full](#results-in-full)
15. [Figures, annotated](#figures-annotated)
16. [Fairness, regulation and honest limitations](#fairness-regulation-and-honest-limitations)
17. [Glossary](#glossary)

---

## 1. What this project does

A bank receives a loan application. It has the applicant's income, existing debts, credit-card behaviour, payment history and the details of the loan requested. It must decide: **approve or decline?**

The pipeline built here:

```
raw application (21 columns)
   └─> feature engineering    (+19 ratios, flags and log transforms)
        └─> imputation + encoding + scaling
             └─> 4 classifiers, each tuned by 5-fold cross-validation
                  └─> champion selected on held-out test ROC-AUC
                       └─> probability calibration (isotonic)
                            └─> decision threshold chosen from a cost matrix
                                 └─> score, risk band, APPROVE / DECLINE
```

**Headline result:** the deployed model (calibrated logistic regression) scores ROC-AUC **0.879**, KS **0.611**, Gini **0.757** on 2,400 held-out applicants. Choosing the decision threshold from the cost of each error rather than defaulting to 0.50 reduced expected loss by **40.9%**.

---

## 2. How to run it

```bash
pip install -r requirements.txt

python src/train.py                  # full run (~25 min: the grid searches are thorough)
python src/train.py --fast --n 4000  # ~1 min, smaller grids
python src/predict.py                # score three demo applicants
python src/predict.py --csv apps.csv # score a file
```

No internet connection is needed — the dataset is generated locally.

---

## 3. Repository layout

```
01_credit_scoring/
├── README.md                  <- you are here
├── requirements.txt
├── src/
│   ├── data.py                <- the data-generating process (the "loan book")
│   ├── features.py            <- feature engineering as a sklearn transformer
│   ├── evaluation.py          <- metrics, threshold selection, all plots
│   ├── train.py               <- the end-to-end experiment
│   └── predict.py             <- scoring new applicants + scorecard mapping
├── data/
│   └── credit_applications.csv
├── artifacts/
│   ├── credit_model.joblib    <- the deployable pipeline
│   ├── train_log.txt          <- the run this README quotes
│   ├── cv_results.csv, test_metrics_at_0.5.csv, threshold_policies.csv,
│   ├── calibration_comparison.csv, permutation_importance.csv,
│   ├── logistic_coefficients.csv, summary.json
└── figures/                   <- 9 PNGs
```

---

## 4. The dataset — and why it is simulated

**This is simulated data, and you should always say so out loud.** The environment this was built in has no internet access, so downloading German Credit or Lending Club was not possible. Rather than ship a 50-row toy CSV, `src/data.py` implements an explicit **data-generating process (DGP)** for 12,000 loan applications.

That turns out to be a *pedagogical advantage*, because we know the ground truth. The DGP is built around one central idea:

> There is a latent trait — call it **financial discipline** — that we never observe. It influences income stability, credit utilisation, late payments and enquiries, *and* it independently influences default. Every observable in the file is a noisy fingerprint of it.

This is exactly the structure of real credit data, and it is why credit scoring works at all. It also produces the properties that make the modelling interesting:

| Property | How it appears | Why it matters |
|---|---|---|
| Class imbalance | 11.78% default rate (1:7.5) | Accuracy becomes useless |
| Right-skewed money | Income is lognormal | Motivates log transforms |
| Ratios, not levels | Debt is drawn *relative* to income | Motivates feature engineering |
| Informative missingness | `months_since_last_delinquency` is NaN for the 67% who were never late | NaN here is **good news** |
| Missing-at-random damage | 1.5–4% holes in income, employment, accounts | Forces imputation |
| A genuine interaction | `1.30 × utilisation × DTI` in the log-odds | Linear models need help; trees do not |
| Irreducible noise | `N(0, 0.35)` added to the log-odds | Sets a Bayes-error ceiling — perfect accuracy is *impossible*, which is realistic |

**Transferring this:** when you get real data, spend the first hour writing down what you believe the DGP is. Which variables are causes, which are consequences, which are proxies for something unmeasured? That belief tells you what to engineer, what to distrust, and what a plausible accuracy ceiling looks like.

---

## Lesson 1: Feature engineering is where domain knowledge enters

> **Credit risk lives in ratios, not in levels.**

A £40,000 debt is prudent on a £300,000 income and catastrophic on a £25,000 one. The raw columns `total_debt` and `annual_income` contain that information, but only jointly, and only through a division.

Can a model just learn the division? A tree approximates a smooth ratio boundary with an ever-finer staircase of axis-aligned splits — it needs depth and data to do badly what one feature does perfectly. A linear model *cannot* express it at all.

`src/features.py` adds 19 features in five families:

**Affordability**
```python
debt_to_income       = total_debt / annual_income
payment_to_income    = (monthly_debt_payment * 12) / annual_income
loan_to_income       = loan_amount / annual_income
total_payment_burden = (existing + new loan payments) * 12 / annual_income
```

**Revolving behaviour** — `credit_utilisation = revolving_balance / revolving_limit` is one of the strongest real-world predictors, plus `available_credit` and a `high_utilisation_flag` at 80%.

**Payment history** — `delinquency_rate` normalises late payments by the length of the file (3 lates in 20 years ≠ 3 lates in 2 years), `severe_delinquency_share` is the fraction that escalated to 90 days.

**Credit-file depth** — `inquiries_per_account`, `credit_age_ratio = history / (age - 17)`, `thin_file_flag`.

**Transformations** — `log1p` on the three money columns, and one explicit interaction `util_x_dti`.

### The informative-missingness trick

```python
df["no_delinquency_flag"] = df["months_since_last_delinquency"].isna().astype(int)
```

`months_since_last_delinquency` is NaN precisely when the applicant has **never been late** — the single best thing a credit file can say. A median imputer would replace that NaN with "18 months since last delinquency", converting the best applicants into mediocre ones. Creating the flag *before* imputing preserves the signal.

> **General principle:** before you impute anything, ask *why* the value is missing. Missing-completely-at-random can be imputed freely. Missing-for-a-reason must be flagged first. This is the difference between MCAR, MAR and MNAR, and it is worth more accuracy than most hyperparameter tuning.

---

## Lesson 2: Pipelines and the leakage you cannot see

Every transformation lives **inside** a `sklearn.Pipeline`:

```python
Pipeline([
    ("engineer", CreditFeatureEngineer()),   # ratios & flags
    ("prep",     ColumnTransformer(...)),    # impute, scale, one-hot
    ("clf",      LogisticRegression(...)),
])
```

This is not tidiness. It is correctness.

**The leak.** Suppose you compute the median income over the whole dataset to fill missing values, then split into train and test. That median was computed using test rows. Information has flowed backwards from test to train. Your cross-validation score is now optimistic and you will not find out until production.

Inside a Pipeline, `fit` runs on the training fold only. The medians, the scaler's mean and standard deviation, the one-hot vocabulary — all learned from training data, then *applied* to validation data.

The same object also solves **training/serving skew**: `predict.py` calls `model.predict_proba(raw_dataframe)` and every transformation replays identically. There is no "remember to also log the income" step to forget six months later.

> **Rule:** if a step learns anything from data (a mean, a median, a category list, a scaling factor, a PCA basis), it belongs inside the Pipeline. If it is a pure function of one row, it can live outside — but put it inside anyway, so serving stays consistent.

---

## Lesson 3: Class imbalance

11.78% of applicants default. A model predicting "will repay" for **every single applicant** scores **88.2% accuracy** and catches zero defaults.

Three defences are used here:

**1. Stratified splitting.** `train_test_split(..., stratify=y)` and `StratifiedKFold` keep the 11.78% rate in every split. With random splitting, a fold could easily land at 9% or 14%, adding noise to your comparisons for no reason.

**2. `class_weight="balanced"`.** Re-weights the loss function so the minority class contributes as much total weight as the majority — internally, weight ∝ `n_samples / (n_classes × n_class_samples)`. A missed default now costs the optimiser ~7.5× a false alarm.

**3. Metrics that survive imbalance.** ROC-AUC, PR-AUC, KS — never accuracy. See Lesson 6.

**What was deliberately *not* used: SMOTE.** Synthetic oversampling is popular and, for tabular credit data, usually a mistake. It interpolates between minority samples in feature space, inventing applicants who never existed and, worse, systematically distorting the predicted probabilities so they no longer estimate real default rates. Since Lesson 7 shows we need honest probabilities for the expected-loss arithmetic, re-weighting plus calibration is the better route.

---

## Lesson 4: The four models, and what each one assumes

| Model | Core assumption | Strength | Weakness |
|---|---|---|---|
| **Logistic Regression** | log-odds are linear in features | interpretable, calibratable, regulator-friendly, cannot over-fit much | cannot see interactions you did not hand it |
| **Decision Tree** | target is piecewise-constant on axis-aligned boxes | fully explainable, handles interactions | high variance; a different sample gives a different tree |
| **Random Forest** | many over-fit trees, decorrelated, average out | robust, little tuning needed | no longer readable; can be over-smooth |
| **Gradient Boosting** | each new tree fixes the ensemble's current errors | usually the strongest on tabular data | slow to train, easy to over-fit, needs tuning |

### Logistic regression

Models `log(p / (1 - p)) = β₀ + β₁x₁ + ... + βₙxₙ`. The reason it dominates real credit scorecards is not accuracy but **auditability**: `exp(βᵢ)` is an odds ratio, and the whole model converts into a points table a regulator can read. `C` is the *inverse* regularisation strength — small `C` means strong shrinkage. Tuning selected `C = 0.05`, i.e. fairly heavy regularisation, which is expected with 40 correlated features.

### Decision tree

The clearest demonstration of over-fitting available. Unconstrained, it drives every leaf to a single class and memorises the training set. The grid searched `max_depth` and `min_samples_leaf`, and CV chose **depth 4 with ≥150 samples per leaf** — a *very* shallow tree. That is cross-validation actively resisting over-fitting.

### Random forest — bagging

Two sources of decorrelation: each tree sees a bootstrap resample of the rows, and each *split* considers only a random subset of features (`max_features="sqrt"`). Averaging `B` estimators with variance `σ²` and pairwise correlation `ρ` gives variance `ρσ² + (1-ρ)σ²/B`. The random feature subset drives `ρ` down, which is what makes the whole thing work — plain bagging alone leaves the trees too similar.

### Gradient boosting

Sequential, not parallel: tree `m` is fit to the *negative gradient of the loss* with respect to the current ensemble's predictions. Trees are deliberately tiny (CV chose `max_depth=2`) because boosting wants many weak learners, not a few strong ones. `learning_rate=0.05` shrinks each tree's contribution; `subsample=0.8` adds stochasticity. This is the same algorithm family as XGBoost and LightGBM.

---

## Lesson 5: Cross-validation

A single train/test split gives one number with unknown error bars. **5-fold stratified cross-validation** splits the training set into five parts, trains on four, validates on the fifth, and rotates — five estimates instead of one, and their standard deviation tells you how much to trust the mean.

`GridSearchCV` wraps this around the hyperparameter grid: for every combination, run the 5-fold CV; keep the best average. Random Forest's grid was 4 × 4 × 2 = 32 combinations × 5 folds = **160 model fits** (490 seconds), Gradient Boosting's 24 × 5 = 120 fits (998 seconds).

**Read the standard deviations.**

```
LogisticRegression   CV ROC-AUC = 0.8710 (±0.0124)
RandomForest         CV ROC-AUC = 0.8657 (±0.0104)
GradientBoosting     CV ROC-AUC = 0.8653 (±0.0107)
DecisionTree         CV ROC-AUC = 0.8479 (±0.0100)
```

Logistic regression's lead over Random Forest is 0.0053 while the fold-to-fold spread is ~0.011. **Those three models are statistically indistinguishable.** The honest conclusion is not "logistic regression wins" but "the top three tie, so pick on other grounds" — and on interpretability, training cost and calibratability, logistic regression is the clear choice anyway.

The Decision Tree's gap (−0.023, about 2 standard deviations) *is* real, and it is the expected price of a single high-variance model.

> **Watch for:** a bar chart of model scores without error bars is a chart designed to mislead you. Always plot the spread.

**Why linear did so well here:** the DGP's log-odds are mostly linear, and we *handed* the model its one non-linear term as the engineered `util_x_dti` feature. That is feature engineering doing the trees' job for them — and a fair demonstration that good features can beat a fancier model.

---

## Lesson 6: Reading the metrics properly

Test-set results at the naive 0.50 threshold (2,400 applicants):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | KS | Brier |
|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 0.804 | 0.355 | **0.806** | 0.492 | **0.879** | **0.605** | **0.614** | 0.138 |
| GradientBoosting | **0.905** | **0.704** | 0.336 | 0.455 | 0.875 | 0.591 | 0.598 | **0.071** |
| RandomForest | 0.834 | 0.390 | 0.724 | **0.507** | 0.868 | 0.564 | 0.580 | 0.117 |
| DecisionTree | 0.793 | 0.334 | 0.760 | 0.464 | 0.838 | 0.459 | 0.566 | 0.151 |

**Look at the accuracy column and then ignore it forever.** Gradient Boosting has the best accuracy (0.905) *and* the worst recall (0.336) — it achieves high accuracy by mostly predicting "will repay", which is what accuracy rewards under imbalance. Meanwhile the do-nothing model scores 0.882. GB's "win" is +2.3 points over predicting nothing.

**Precision vs Recall.** Every classifier trades one against the other:
- **Precision** (0.355 for LR) = of applicants we flagged as risky, 35.5% actually defaulted.
- **Recall / Sensitivity** (0.806) = of applicants who actually defaulted, we caught 80.6%.

LR at 0.50 is in high-recall mode, GB in high-precision mode. Neither is "better" — they are different points on the same trade-off, and Lesson 8 shows how to choose deliberately.

**F1** is their harmonic mean, `2PR/(P+R)`. Harmonic, not arithmetic, so a lopsided classifier scores badly: 100% recall at 12% precision gives F1 = 0.21, not 0.56.

**ROC-AUC = 0.879** is threshold-free: the probability that a randomly chosen defaulter is scored riskier than a randomly chosen non-defaulter. 0.5 = coin flip, 1.0 = perfect.

**PR-AUC = 0.605** is the *honest* view under imbalance. The ROC curve's x-axis is the false-positive rate, whose denominator is the 2,117 non-defaulters — so hundreds of false alarms barely move it. Precision's denominator is only the flagged applicants, so it reacts immediately. Compare against the base rate: a random model scores PR-AUC ≈ 0.118, so 0.605 is a **5.1× lift**.

> **Rule of thumb:** with imbalance worse than about 1:4, report PR-AUC alongside ROC-AUC. ROC-AUC can look respectable while the model is unusable in practice.

**KS = 0.611** — the maximum gap between the cumulative score distributions of defaulters and non-defaulters. This is the number credit-risk teams quote in meetings. Below 0.20 is weak; 0.20–0.40 usable; above 0.40 strong.

**Gini = 2 × AUC − 1 = 0.757** — the same information as AUC, rescaled. European credit teams use Gini; American ones use AUC.

**Brier score** — mean squared error of the probabilities, lower is better. It measures something the other metrics cannot: *calibration*. Note that Gradient Boosting's 0.071 beats LR's 0.138 despite LR having better AUC. That is the subject of the next lesson.

---

## Lesson 7: Calibration — ranking is not probability

This was the most instructive result in the whole project.

Logistic regression ranked best (AUC 0.879) but had a **terrible Brier score (0.138)**. The diagnostic:

```
mean predicted P(default):  raw = 0.333    actual = 0.118
```

The model thinks a third of the portfolio will default. The truth is 11.8%. It is off by a factor of nearly three.

**This is not a bug — it is `class_weight="balanced"` doing exactly what we asked.** Re-weighting tells the model the world is 50/50 when it is really 88/12, so every predicted probability shifts upward. **Ranking metrics are invariant to any monotone distortion**, so AUC and KS never noticed.

**The calibration plot confirms the cause almost perfectly.** Three of the four models were given `class_weight="balanced"` — LogisticRegression, DecisionTree and RandomForest — and all three sag far below the diagonal in `figures/03_calibration.png`. The fourth, GradientBoosting, is the one model that was *not* re-weighted (`GradientBoostingClassifier` has no `class_weight` parameter), and it lands almost exactly on the diagonal, with the best Brier score in the table (0.071) despite ranking third on AUC.

That is a clean natural experiment: re-weighted → miscalibrated, not re-weighted → calibrated, with no other systematic difference between the two groups. It is worth pausing on, because it is the kind of confirmation you should look for whenever you think you have diagnosed a problem — a mechanism that predicts *which* models are affected is far stronger evidence than one that just explains the symptom.

### Why it matters

You cannot compute expected loss from a probability that is 3× too large. Risk-based pricing, capital provisioning, portfolio-level loss forecasting — all need `P(default)` to *mean* P(default).

### The fix

`CalibratedClassifierCV` refits the model on internal CV folds and learns a monotone map from raw score to honest probability on the held-out parts:

| | ROC-AUC | PR-AUC | Brier | Log-loss |
|---|---|---|---|---|
| LogisticRegression (raw) | 0.8790 | 0.6045 | 0.1383 | 0.4286 |
| LogisticRegression (isotonic) | 0.8786 | 0.6017 | **0.0696** | **0.2386** |

Mean predicted risk: 0.333 → **0.118**, exactly matching the actual 0.118.

**ROC-AUC moved by 0.0004** — because calibration is monotone and cannot change the ranking. **Brier halved and log-loss nearly halved.**

**Two methods:**
- **Isotonic** — non-parametric, fits any monotone shape, needs a few thousand samples or it over-fits. Used here (9,600 training rows).
- **Sigmoid (Platt scaling)** — fits a 2-parameter logistic; works on small data, but only if the miscalibration actually is sigmoid-shaped.

> **Takeaway:** AUC tells you the model *ranks*. Brier and the reliability diagram tell you the model *knows how likely things are*. Any pipeline that re-weights, resamples, or uses SVMs / naive Bayes / boosted trees should be checked for calibration before its probabilities are used as numbers.

---

## Lesson 8: A classifier is not a decision

A model outputs a probability. A **policy** turns that probability into approve/decline by comparing it to a threshold. Choosing 0.5 is a decision — usually a bad one, and usually made by accident.

The two errors do not cost the same:
- **False negative** (approve someone who defaults): lose a large fraction of principal. Set to **£5,000**.
- **False positive** (decline someone who would have repaid): lose the margin. Set to **£700**.

The ratio ~7:1 is what matters, not the absolute figures. Sweeping every threshold and picking the minimum of `FN × 5000 + FP × 700`:

| Policy | Threshold | Precision | Recall | TP | FN | FP |
|---|---|---|---|---|---|---|
| Naive | 0.500 | 0.729 | 0.343 | 97 | 186 | 36 |
| Best F1 | 0.314 | 0.587 | 0.558 | 158 | 125 | 111 |
| **Min expected cost** | **0.125** | 0.350 | **0.813** | **230** | **53** | 428 |

```
Expected loss @ 0.50  :  £955,200
Expected loss @ 0.125 :  £564,600     -> saves £390,600  (40.9%)
```

**A 41% reduction in losses, with no change to the model at all.** Only the threshold moved.

Read the middle rows to understand what you bought: catching 133 more defaulters (97 → 230) cost 392 extra false alarms (36 → 428). At a 7:1 cost ratio that trade is strongly positive. At 2:1 it would not be — which is why you must write the cost matrix down rather than inherit 0.5 by default.

Note also that "best F1" (0.314) sits between the two. F1 implicitly assumes the errors cost the same. When you know they do not, optimise the thing you actually care about.

> **This is the single most transferable idea in the project.** Fraud detection, medical screening, churn, spam, predictive maintenance — all of them are threshold problems dressed up as classification problems. Tuning a model from AUC 0.879 to 0.889 is hard work; moving the threshold is free and here it was worth far more.

### From probability to score

`predict.py` maps probability onto a FICO-style scale using the industry PDO (points-to-double-the-odds) transform:

```
score = offset + factor × ln(odds_good_to_bad),   factor = PDO / ln 2
```

With `PDO = 50`, `600 = 19:1 odds`, every 50 points doubles the good:bad odds. The transform is monotone, so it changes nothing about the decision — it exists so a human can read it.

```
Model    : LogisticRegression + isotonic calibration
Policy   : min_cost  ->  decline if P(default) >= 0.125

 applicant  P(default)  score        band decision
     prime      0.0009    850   A - prime  APPROVE
borderline      0.3252    440 E - decline  DECLINE
 high risk      0.9909    300 E - decline  DECLINE
```

Worth comparing against the *uncalibrated* model, which scored the same three applicants at 0.019 / 0.625 / 1.000 and put the prime borrower in band B. Calibration did not change a single decision — the ranking is identical — but it changed every number a human or a pricing engine would read.

---

## Lesson 9: Explaining the model

### Permutation importance

Shuffle one column, re-score, measure how much test ROC-AUC drops. Model-agnostic, works through the whole Pipeline, and measures importance on *held-out* data.

| Feature | Δ ROC-AUC | ± |
|---|---|---|
| revolving_balance | 0.1374 | 0.0051 |
| revolving_limit | 0.1119 | 0.0056 |
| total_debt | 0.0542 | 0.0056 |
| annual_income | 0.0457 | 0.0046 |
| num_late_30d_2y | 0.0292 | 0.0034 |
| credit_history_years | 0.0149 | 0.0034 |
| num_late_90d_2y | 0.0064 | 0.0007 |

**Interpret this carefully.** `revolving_balance` and `revolving_limit` top the table not because either matters alone, but because *their ratio* — `credit_utilisation` — is the strongest single predictor. Permutation importance is computed on the **raw input columns** (that is where the shuffling happens), so the credit for an engineered feature is attributed back to its ingredients. Shuffle either one and the ratio is destroyed.

**Two known limitations, worth internalising:**
1. **Correlated features share credit and each looks weak.** If two columns carry the same information, shuffling one leaves the other to compensate, so both score low. Never conclude "unimportant" from a low permutation score without checking the correlation structure.
2. **Shuffling creates impossible rows** — an applicant with a £200k income and a £600 credit limit. The model is evaluated off its training distribution, which can distort the estimate.

Why not the tree's built-in `feature_importances_`? Because Gini importance is biased toward high-cardinality continuous features (they offer more possible split points) and is measured on *training* data, so it rewards over-fitting.

### Coefficients as a scorecard

Because the inputs are standardised, each coefficient is "log-odds change per 1 standard deviation", so magnitudes are directly comparable:

| Feature | Coefficient | Odds ratio |
|---|---|---|
| credit_utilisation | +0.557 | 1.745 |
| employment_type_unemployed | +0.486 | 1.625 |
| log_total_debt | +0.458 | 1.580 |
| num_late_90d_2y | +0.449 | 1.567 |
| credit_history_years | **−0.411** | 0.663 |
| num_late_30d_2y | +0.373 | 1.453 |
| loan_purpose_small_business | +0.317 | 1.374 |
| employment_type_salaried | **−0.248** | 0.780 |

Read the top row as: *holding everything else constant, a 1-SD increase in credit utilisation multiplies the odds of default by 1.75.* Negative coefficients are protective — a longer credit history cuts the odds by a third.

**Sanity-check against the DGP.** The true generative model used utilisation, DTI, payment burden, delinquency counts, credit history and employment type. The model recovered all of them, with the right signs. When you have simulated data, *always* run this check — it is the only situation where you can truly verify that a model learned the right thing rather than an accidental correlation.

---

## Results in full

**Setup:** 12,000 applications, 11.78% default rate, stratified 80/20 split (9,600 train / 2,400 test), 5-fold CV, ROC-AUC as the selection metric. Total runtime 1,532 s.

**Cross-validation on the training set**

| Model | CV ROC-AUC | CV PR-AUC | Best params | Fit time |
|---|---|---|---|---|
| LogisticRegression | 0.8710 ± 0.0124 | 0.580 | `C=0.05` | 4.8 s |
| RandomForest | 0.8657 ± 0.0104 | 0.555 | `max_depth=8, min_samples_leaf=15, max_features=sqrt` | 489.8 s |
| GradientBoosting | 0.8653 ± 0.0107 | 0.568 | `lr=0.05, n_estimators=200, max_depth=2, subsample=0.8` | 997.6 s |
| DecisionTree | 0.8479 ± 0.0100 | 0.459 | `max_depth=4, min_samples_leaf=150` | 6.0 s |

Note the cost asymmetry: logistic regression reached the top score in **4.8 seconds**; gradient boosting spent **998 seconds** to finish 0.006 behind, inside the noise. In a real project that ratio decides what you ship.

**Final deployed model:** `LogisticRegression(C=0.05, class_weight='balanced')` + isotonic calibration, operating at threshold **0.125**.

Final confusion matrix (2,400 applicants, 283 true defaulters):

```
                    Predicted repay    Predicted default
Actual repay             1,689                 428
Actual default              53                 230
```

---

## Figures, annotated

| File | What to look for |
|---|---|
| `01_roc_curves.png` | All five curves bunched together — model choice matters less than you would guess |
| `02_pr_curves.png` | The dashed base-rate line at 0.118 shows the real starting point |
| `03_calibration.png` | Raw LR, DecisionTree and RandomForest sag far **below** the diagonal — at a predicted 0.5 only ~12% actually defaulted, i.e. they over-predict risk. GradientBoosting (never re-weighted) and the calibrated LR sit on the line |
| `04_threshold_sweep.png` | Top: precision and recall crossing. Bottom: the cost curve, with a clear minimum at 0.125 far from 0.50 |
| `05_logreg_coefficients.png` | The scorecard, sorted by absolute effect |
| `06_permutation_importance.png` | With error bars — features whose bars cross zero are not distinguishable from noise |
| `07_confusion_0.50.png` / `08_confusion_mincost.png` | The same model, two policies. 186 missed defaults become 53 |
| `09_score_distribution.png` | The overlap between the two populations *is* the irreducible difficulty of the problem |

---

## Fairness, regulation and honest limitations

A model that decides who gets credit is a regulated product. This project would not be deployable as-is, and knowing why is part of the lesson.

**1. Proxy discrimination.** No protected attribute (race, sex, religion) is used. That is not sufficient. `region` correlates with demographics in every real country, and postcode is the classic proxy — redlining is what happens when a model learns geography instead of risk. A real deployment needs disparate-impact testing (e.g. the four-fifths rule) on the *outcomes*, not just an audit of the inputs.

**2. Right to explanation.** Under ECOA/Regulation B in the US and GDPR Art. 22 in the EU, a declined applicant is entitled to specific principal reasons. This is a large part of why scorecards are still linear: `predict.py` can state "declined due to high utilisation and two 90-day delinquencies" directly from the coefficients. A 600-tree ensemble makes this genuinely hard.

**3. `interest_rate` is a leaky feature.** The lender already priced this applicant using its incumbent scorecard, so `interest_rate` partly encodes an existing model's opinion rather than fundamental risk. It stayed in because real datasets have exactly this problem, but a production model should either exclude it or verify it is available *before* pricing at inference time. **Always ask of every feature: would this value actually exist, at this value, at the moment I need to predict?**

**4. Selection bias / reject inference.** Real training data only contains applicants who were *approved* — you never observe whether a rejected applicant would have repaid. The model is trained on a censored sample and extrapolates into a region it has never seen. This is one of the hardest problems in credit modelling and the simulation sidesteps it entirely.

**5. Population drift.** A scorecard trained in 2019 was worthless in 2020. Default behaviour shifts with the macroeconomy, so PSI (Population Stability Index) monitoring and periodic refits are mandatory in practice.

**6. The costs are invented.** £5,000 and £700 were chosen to be plausible. Real loss-given-default depends on recovery rates, collections cost and the loan's size and term. The *method* transfers; the numbers do not.

---

## Glossary

| Term | Meaning |
|---|---|
| **AUC / ROC-AUC** | P(a random positive scores above a random negative). 0.5 = random |
| **Bagging** | Bootstrap Aggregating: train on resamples, average — reduces variance |
| **Base rate** | The proportion of positives; here 11.78% |
| **Boosting** | Fit each new model to the current ensemble's errors — reduces bias |
| **Brier score** | Mean squared error of predicted probabilities |
| **Calibration** | Do predicted probabilities match observed frequencies? |
| **DTI** | Debt-to-Income ratio |
| **F1** | Harmonic mean of precision and recall |
| **Gini** | `2 × AUC − 1` |
| **Isotonic regression** | Non-parametric monotone fit; used to recalibrate |
| **KS statistic** | Max separation between the two cumulative score distributions |
| **Leakage** | Information from outside the training fold reaching the model |
| **PDO** | Points to Double the Odds — scorecard scaling constant |
| **PR-AUC / AP** | Area under the precision–recall curve |
| **Precision / PPV** | TP / (TP + FP) |
| **Recall / Sensitivity** | TP / (TP + FN) |
| **Stratification** | Preserving class proportions when splitting |
| **Utilisation** | Revolving balance ÷ revolving limit |

---

## What to take to the next project

1. Write down the data-generating process before you model.
2. Engineer ratios; hand the model the domain knowledge it cannot invent.
3. Put every learned transformation inside a Pipeline.
4. Never trust accuracy under imbalance.
5. Report standard deviations, and refuse to declare a winner inside the noise.
6. Check calibration whenever you re-weight or resample.
7. Choose the threshold from the cost of being wrong — it is usually worth more than a better model.
8. Explain the model on held-out data, and sanity-check the explanation against what you believe is true.
