"""Nested Group-CV Linear Probe + hierarchical bootstrap, per docs/plan.md 5.2/5.4/5.5.

Design (see docs/plan.md for the rationale):
  - Outer loop: precomputed `outer_fold` column (lib/hist_data.assign_outer_folds),
    slide-level StratifiedGroupKFold. Every slide's patches are always entirely in
    train or entirely in the held-out fold.
  - Inner loop: for each outer fold, a fresh slide-level StratifiedGroupKFold on
    that fold's training slides only, used as the `cv` for a scikit-learn
    GridSearchCV over the LogisticRegression regularization strength C. Nested
    this way, no slide used for early-stopping/hyperparameter choice for a given
    outer test fold ever appears in that fold's test set.
  - StandardScaler is fit on the outer-train split only and applied to both train
    and test (never fit on test data).
  - Predictions are collected out-of-fold across all outer folds, covering every
    patch in the dataset exactly once, then a single hierarchical (slide-level)
    bootstrap is run over that pooled out-of-fold set to get one CI per metric.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Extends two decades below the scikit-learn default range: with the initial
# 1e-3 lower bound, every outer fold of every model selected the boundary value
# 1e-3 on the 7-class strata, i.e. the search was saturating and the optimum
# could lie outside the grid. That biases the comparison against the
# higher-dimensional embeddings (which need stronger regularization at fixed
# n), exactly the unfairness docs/plan.md 5.4 asks us to rule out.
C_GRID = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
N_INNER_SPLITS = 3
N_BOOTSTRAP = 1000


@dataclass
class ProbeResult:
    per_fold_best_c: list[float] = field(default_factory=list)
    oof_pred: np.ndarray = None  # (N,) predicted label, out-of-fold
    oof_proba: np.ndarray = None  # (N, n_classes)
    classes_: np.ndarray = None


@dataclass
class BootstrapResult:
    """Point estimates + CIs, and the raw per-replicate metric values.

    The replicates are kept (rather than only their percentiles) so that two
    models evaluated on the same stratum can be compared with a *paired*
    bootstrap -- see `paired_bootstrap_diff`. docs/plan.md 5.5 requires stating
    whether a between-model difference is significant, and comparing two
    independently-computed CIs for overlap does not answer that question.
    """

    summary: dict = field(default_factory=dict)
    replicates: dict[str, np.ndarray] = field(default_factory=dict)
    # Identifies the resampling universe; a paired comparison is only valid
    # between runs whose slide set (and therefore bootstrap draw) is identical.
    slides_fingerprint: str = ""


def run_nested_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    outer_fold: np.ndarray,
    seed: int = 42,
) -> ProbeResult:
    """Fit+evaluate a StandardScaler -> LogisticRegression linear probe with
    nested Group K-Fold CV. Returns pooled out-of-fold predictions/probabilities.
    """
    label_encoder = LabelEncoder().fit(y)
    y_enc = label_encoder.transform(y)

    n = len(y)
    n_classes = len(label_encoder.classes_)
    oof_pred = np.full(n, -1, dtype=int)
    oof_proba = np.zeros((n, n_classes), dtype=float)
    per_fold_best_c = []

    for fold in sorted(np.unique(outer_fold)):
        train_idx = np.where(outer_fold != fold)[0]
        test_idx = np.where(outer_fold == fold)[0]

        scaler = StandardScaler().fit(X[train_idx])
        X_train = scaler.transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])
        y_train, y_test_groups = y_enc[train_idx], groups[train_idx]

        # Inner loop: nested StratifiedGroupKFold on this fold's train slides only.
        n_inner = min(N_INNER_SPLITS, len(np.unique(y_train)), len(np.unique(y_test_groups)))
        n_inner = max(n_inner, 2)
        inner_cv = list(
            StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=seed).split(
                X_train, y_train, groups=y_test_groups
            )
        )

        search = GridSearchCV(
            LogisticRegression(max_iter=2000),  # default penalty is L2
            param_grid={"C": C_GRID},
            cv=inner_cv,
            scoring="balanced_accuracy",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        per_fold_best_c.append(float(search.best_params_["C"]))

        best_model = search.best_estimator_
        oof_pred[test_idx] = best_model.predict(X_test)
        proba = best_model.predict_proba(X_test)
        # GridSearchCV's estimator only sees classes present in this fold's
        # train split; scatter into the full class index space.
        for local_j, cls in enumerate(best_model.classes_):
            oof_proba[test_idx, cls] = proba[:, local_j]

    assert (oof_pred >= 0).all(), "Every sample must be covered by exactly one outer fold."
    return ProbeResult(
        per_fold_best_c=per_fold_best_c,
        oof_pred=oof_pred,
        oof_proba=oof_proba,
        classes_=label_encoder.classes_,
    )


def _compute_metrics(y_true_enc: np.ndarray, pred: np.ndarray, proba: np.ndarray, n_classes: int) -> dict:
    metrics = {
        "balanced_accuracy": balanced_accuracy_score(y_true_enc, pred),
        "macro_f1": f1_score(y_true_enc, pred, average="macro"),
    }
    try:
        if n_classes == 2:
            metrics["auroc_ovr"] = roc_auc_score(y_true_enc, proba[:, 1])
        else:
            metrics["auroc_ovr"] = roc_auc_score(
                y_true_enc, proba, multi_class="ovr", average="macro", labels=np.arange(n_classes)
            )
    except ValueError:
        # e.g. a class missing from y_true_enc in a small bootstrap resample.
        metrics["auroc_ovr"] = float("nan")
    return metrics


def per_class_report(y: np.ndarray, result: ProbeResult) -> dict:
    """Per-class precision/recall/F1/support and the confusion matrix.

    Computed once on the pooled out-of-fold predictions (not bootstrapped): the
    macro metrics say how well a model does overall, this says *which* organs it
    confuses, which is what the UMAP can only hint at.
    """
    label_encoder = LabelEncoder().fit(result.classes_)
    y_enc = label_encoder.transform(y)
    labels = np.arange(len(result.classes_))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_enc, result.oof_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_enc, result.oof_pred, labels=labels)
    return {
        "classes": [str(c) for c in result.classes_],
        "per_class": {
            str(cls): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, cls in enumerate(result.classes_)
        },
        # Row = true class, column = predicted class, ordered as `classes`.
        "confusion_matrix": cm.tolist(),
    }


def hierarchical_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    result: ProbeResult,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = 42,
) -> BootstrapResult:
    """Slide-level bootstrap over pooled out-of-fold predictions (docs/plan.md 5.5).

    Patch-level resampling would treat within-slide patches as independent,
    understating the true variance; resampling whole slides (with replacement)
    respects the correlation between patches from the same slide.

    The draw is a pure function of (seed, sorted slide ids), so two models
    evaluated on the same stratum see the same sequence of resampled slide sets
    and their replicate arrays are paired element-wise.
    """
    label_encoder = LabelEncoder().fit(result.classes_)
    y_enc = label_encoder.transform(y)
    n_classes = len(result.classes_)

    unique_slides = np.unique(groups)
    slide_to_positions = {s: np.where(groups == s)[0] for s in unique_slides}

    point = _compute_metrics(y_enc, result.oof_pred, result.oof_proba, n_classes)

    rng = np.random.default_rng(seed)
    boot_metrics: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n_bootstrap):
        sampled_slides = rng.choice(unique_slides, size=len(unique_slides), replace=True)
        idx = np.concatenate([slide_to_positions[s] for s in sampled_slides])
        m = _compute_metrics(y_enc[idx], result.oof_pred[idx], result.oof_proba[idx], n_classes)
        for k, v in m.items():
            boot_metrics[k].append(v)

    summary = {}
    replicates = {}
    for k, point_value in point.items():
        # NaNs (a class absent from a resample) are kept in `replicates` so the
        # arrays stay index-aligned across models for the paired test; they are
        # dropped only for this run's own percentile CI.
        raw = np.asarray(boot_metrics[k], dtype=float)
        replicates[k] = raw
        vals = raw[~np.isnan(raw)]
        ci_lower, ci_upper = (np.percentile(vals, [2.5, 97.5]) if len(vals) else (float("nan"), float("nan")))
        summary[k] = {
            "point_estimate": point_value,
            "ci_lower_95": float(ci_lower),
            "ci_upper_95": float(ci_upper),
            "n_bootstrap": int(len(vals)),
        }

    return BootstrapResult(
        summary=summary,
        replicates=replicates,
        slides_fingerprint=slides_fingerprint(unique_slides, seed=seed, n_bootstrap=n_bootstrap),
    )


def slides_fingerprint(unique_slides: np.ndarray, seed: int, n_bootstrap: int) -> str:
    """Short digest of the bootstrap resampling universe.

    Two runs with the same fingerprint drew the same slide samples, so their
    replicate arrays may be subtracted element-wise. Guards against silently
    pairing runs whose patch sets differ (e.g. one model dropped more patches as
    background upstream, changing its slide list).
    """
    payload = "|".join([str(seed), str(n_bootstrap), *(str(s) for s in unique_slides)])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def paired_bootstrap_diff(
    replicates_a: np.ndarray,
    replicates_b: np.ndarray,
) -> dict:
    """Paired slide-level bootstrap CI for the difference A - B on one metric.

    Both inputs must come from runs with the same `slides_fingerprint`, so that
    element i of each was computed on the identical resampled slide set. Pairing
    cancels the (large) between-slide variance that dominates each model's
    marginal CI, which is why this can resolve differences that overlapping
    marginal CIs cannot.
    """
    if len(replicates_a) != len(replicates_b):
        raise ValueError(f"replicate arrays differ in length: {len(replicates_a)} vs {len(replicates_b)}")

    diff = np.asarray(replicates_a, dtype=float) - np.asarray(replicates_b, dtype=float)
    diff = diff[~np.isnan(diff)]
    if not len(diff):
        return {"delta": float("nan"), "ci_lower_95": float("nan"), "ci_upper_95": float("nan"),
                "p_value_two_sided": float("nan"), "n_bootstrap": 0, "significant_at_95": False}

    ci_lower, ci_upper = np.percentile(diff, [2.5, 97.5])
    # Two-sided bootstrap p-value: how far the replicate distribution of the
    # difference sits from zero.
    frac_le = float(np.mean(diff <= 0))
    frac_ge = float(np.mean(diff >= 0))
    p_value = min(1.0, 2.0 * min(frac_le, frac_ge))
    return {
        "delta": float(np.mean(diff)),
        "ci_lower_95": float(ci_lower),
        "ci_upper_95": float(ci_upper),
        "p_value_two_sided": p_value,
        "n_bootstrap": int(len(diff)),
        "significant_at_95": bool(ci_lower > 0 or ci_upper < 0),
    }


def plot_umap(
    X: np.ndarray,
    labels: np.ndarray,
    title: str,
    out_path,
    seed: int = 42,
) -> None:
    """Fit UMAP on (all) standardized features and save a 2D scatter colored by label."""
    import matplotlib.pyplot as plt
    import umap
    from sklearn.preprocessing import StandardScaler

    X_scaled = StandardScaler().fit_transform(X)
    embedding = umap.UMAP(random_state=seed).fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(6, 6))
    for label in sorted(set(labels)):
        mask = labels == label
        ax.scatter(embedding[mask, 0], embedding[mask, 1], s=4, alpha=0.6, label=label)
    ax.set_title(title)
    ax.legend(markerscale=3, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
