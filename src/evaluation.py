"""
Evaluation utilities: metrics, threshold selection, and plots.

The theme of this module is that **a classifier is not a decision rule.** A model
outputs a probability; a *policy* turns that probability into an approve/decline
decision by comparing it to a threshold. Accuracy at the default 0.5 threshold is
almost always the wrong thing to optimise for credit, because:

  * the classes are imbalanced (~12% default), so the do-nothing model that
    predicts "will repay" for every single applicant already scores 88%
    accuracy -- while catching zero defaults. Accuracy is blind to *which*
    mistake you make.
  * the two errors cost wildly different amounts. Approving a defaulter loses a
    large fraction of the principal; declining a good applicant loses only the
    margin you would have earned.

So we report threshold-free rankings metrics (ROC-AUC, PR-AUC, KS, Gini) *and*
we choose an operating threshold explicitly from a cost matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass
class ClassificationReport:
    model: str
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    ks: float
    gini: float
    brier: float
    log_loss: float
    tn: int
    fp: int
    fn: int
    tp: int

    def as_dict(self):
        return asdict(self)


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov: the maximum vertical gap between the cumulative
    score distributions of defaulters and non-defaulters.

    KS is the metric credit-risk teams actually quote in meetings. It answers
    "at the best possible cut-off, how much better than random is the
    separation?" Values: <0.20 weak, 0.20-0.40 usable, 0.40-0.60 strong.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def score_model(name: str, y_true, y_prob, threshold: float = 0.5) -> ClassificationReport:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, y_prob)

    return ClassificationReport(
        model=name,
        threshold=float(threshold),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(auc),
        pr_auc=float(average_precision_score(y_true, y_prob)),
        ks=ks_statistic(y_true, y_prob),
        gini=float(2 * auc - 1),
        brier=float(brier_score_loss(y_true, y_prob)),
        log_loss=float(log_loss(y_true, np.clip(y_prob, 1e-9, 1 - 1e-9))),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


# ---------------------------------------------------------------------------
# Threshold selection
# ---------------------------------------------------------------------------


def best_f1_threshold(y_true, y_prob) -> float:
    """Threshold maximising F1 -- the standard 'balanced' choice when you have
    no cost information. F1 is the harmonic mean of precision and recall, so it
    punishes lopsided classifiers (100% recall at 12% precision scores badly)."""
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns one more point than thresholds
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


def expected_cost_threshold(
    y_true, y_prob, cost_fn: float = 5_000.0, cost_fp: float = 700.0
) -> tuple[float, float]:
    """Pick the threshold that minimises expected monetary loss.

    cost_fn : loss from approving an applicant who defaults (a False Negative
              of the 'default' class -- we predicted "safe", they defaulted).
    cost_fp : opportunity cost of declining an applicant who would have repaid.

    The ratio is what matters, not the absolute numbers. At 5000:700 ~ 7:1 the
    optimal threshold sits far below 0.5, because it is worth declining seven
    good customers to avoid one charge-off.
    """
    thresholds = np.linspace(0.01, 0.99, 197)
    y_true = np.asarray(y_true)
    costs = []
    for t in thresholds:
        y_pred = (np.asarray(y_prob) >= t).astype(int)
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        costs.append(fn * cost_fn + fp * cost_fp)
    costs = np.asarray(costs, dtype=float)
    i = int(np.argmin(costs))
    return float(thresholds[i]), float(costs[i])


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

_PALETTE = ["#2E5EAA", "#D1495B", "#00798C", "#EDAE49", "#5B2C6F"]


def plot_roc_curves(results: dict[str, np.ndarray], y_true, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=140)
    for i, (name, prob) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc = roc_auc_score(y_true, prob)
        ax.plot(fpr, tpr, lw=2, color=_PALETTE[i % len(_PALETTE)],
                label=f"{name}  (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random (AUC=0.500)")
    ax.set_xlabel("False positive rate\n(good applicants wrongly declined)")
    ax.set_ylabel("True positive rate\n(defaulters correctly caught)")
    ax.set_title("ROC curves - test set")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pr_curves(results: dict[str, np.ndarray], y_true, path):
    base = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=140)
    for i, (name, prob) in enumerate(results.items()):
        prec, rec, _ = precision_recall_curve(y_true, prob)
        ap = average_precision_score(y_true, prob)
        ax.plot(rec, prec, lw=2, color=_PALETTE[i % len(_PALETTE)],
                label=f"{name}  (AP={ap:.3f})")
    ax.axhline(base, ls="--", color="k", lw=1, alpha=0.6,
               label=f"Base rate = {base:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves - test set\n(the honest view under class imbalance)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(y_true, y_pred, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.0, 4.4), dpi=140)
    im = ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, f"{v:,}", ha="center", va="center",
                color="white" if v > cm.max() * 0.55 else "black",
                fontsize=13, fontweight="bold")
    ax.set_xticks([0, 1], ["Predicted\nrepay", "Predicted\ndefault"])
    ax.set_yticks([0, 1], ["Actual\nrepay", "Actual\ndefault"])
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(results: dict[str, np.ndarray], y_true, path):
    """Reliability diagram: of the applicants we scored at ~20% risk, did ~20%
    actually default? A model can rank perfectly (AUC 0.99) and still be badly
    calibrated -- and pricing a loan needs the *probability*, not the rank."""
    fig, ax = plt.subplots(figsize=(6.0, 5.6), dpi=140)
    for i, (name, prob) in enumerate(results.items()):
        frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", lw=1.8, ms=5,
                color=_PALETTE[i % len(_PALETTE)], label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability of default")
    ax.set_ylabel("Observed default frequency")
    ax.set_title("Calibration (reliability) curve")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_threshold_sweep(y_true, y_prob, path, cost_fn=5_000.0, cost_fp=700.0):
    thresholds = np.linspace(0.01, 0.99, 197)
    y_true = np.asarray(y_true)
    prec, rec, f1s, costs = [], [], [], []
    for t in thresholds:
        yp = (np.asarray(y_prob) >= t).astype(int)
        prec.append(precision_score(y_true, yp, zero_division=0))
        rec.append(recall_score(y_true, yp, zero_division=0))
        f1s.append(f1_score(y_true, yp, zero_division=0))
        fn = int(((y_true == 1) & (yp == 0)).sum())
        fp = int(((y_true == 0) & (yp == 1)).sum())
        costs.append(fn * cost_fn + fp * cost_fp)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 7.4), dpi=140, sharex=True)
    ax1.plot(thresholds, prec, label="Precision", color=_PALETTE[0], lw=2)
    ax1.plot(thresholds, rec, label="Recall", color=_PALETTE[1], lw=2)
    ax1.plot(thresholds, f1s, label="F1", color=_PALETTE[2], lw=2)
    ax1.axvline(thresholds[int(np.argmax(f1s))], ls=":", color=_PALETTE[2],
                label=f"best-F1 @ {thresholds[int(np.argmax(f1s))]:.2f}")
    ax1.set_ylabel("Score")
    ax1.set_title("Everything depends on the decision threshold")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    costs = np.asarray(costs)
    ax2.plot(thresholds, costs / 1e3, color=_PALETTE[4], lw=2)
    tstar = thresholds[int(np.argmin(costs))]
    ax2.axvline(tstar, ls=":", color=_PALETTE[4],
                label=f"min-cost @ {tstar:.2f}")
    ax2.axvline(0.5, ls="--", color="k", alpha=0.5, label="naive 0.50")
    ax2.set_xlabel("Decision threshold (decline if P(default) >= t)")
    ax2.set_ylabel(f"Expected loss, thousands\n(FN={cost_fn:,.0f}, FP={cost_fp:,.0f})")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_feature_importance(names, values, path, title, top_n=20, xlabel="Importance"):
    order = np.argsort(values)[::-1][:top_n][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(order) + 1.6), dpi=140)
    ax.barh(range(len(order)), np.asarray(values)[order], color=_PALETTE[0])
    ax.set_yticks(range(len(order)), [names[i] for i in order], fontsize=8.5)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_score_distribution(y_true, y_prob, path):
    """Where the two populations sit on the score axis. The overlap *is* the
    irreducible part of the problem."""
    y_true = np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=140)
    bins = np.linspace(0, max(0.999, float(np.max(y_prob))), 45)
    ax.hist(np.asarray(y_prob)[y_true == 0], bins=bins, alpha=0.65,
            color=_PALETTE[2], label="Repaid", density=True)
    ax.hist(np.asarray(y_prob)[y_true == 1], bins=bins, alpha=0.65,
            color=_PALETTE[1], label="Defaulted", density=True)
    ax.set_xlabel("Predicted probability of default")
    ax.set_ylabel("Density")
    ax.set_title("Score separation between the two populations")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
