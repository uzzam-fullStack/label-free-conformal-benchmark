"""e11_signals.py - E11's label-free warning signals (pre-registration 2, section 7), per trial.

Every signal compares the source fitting half with the target adaptation half; no label is used. Split conformal
prediction's threshold comes from the calibration half, as in the methods. A setting's signal is the mean over its
trials. Fixed before run C5c, which computes them for group B (section 13); C5d uses the same code for the other
groups.
  S1  the drop in mean confidence:             mean max-prob (fitting half) - mean max-prob (adaptation half)
  S2  the rise in mean entropy:                mean entropy (adaptation half) - mean entropy (fitting half)
  S3  the AUC of WCP's domain classifier (methods.domain_classifier_weights: standardized features, logistic
      regression with C = 1), by 5-fold cross-validation on the fitting half (0) against the adaptation half (1):
      stratified folds, shuffled with the trial's seed; the out-of-fold probabilities of all points give one AUC
  S4  the relative change in mean LAC set size: (mean size on the adaptation half - on the fitting half)
                                                / mean size on the fitting half, with split CP's LAC threshold
  S5  the same for APS
  S6  the rise in top-1 disagreement with the other models of the group (same source and target): the mean over
      those models of [share of adaptation-half points whose top-1 labels differ - the same on the fitting half]
Larger values of S1, S2, S3 and S6 mean more apparent shift; S4 and S5 are signed (sets growing > 0).
"""
from __future__ import annotations

import numpy as np

N_FOLDS = 5


def mean_size(S, q) -> float:
    """Mean size of the sets {y : S[x, y] <= q}."""
    return float(np.count_nonzero(np.asarray(S) <= q, axis=1).mean())


def cv_auc(X_src, X_tgt, seed: int, C: float = 1.0) -> float:
    """S3: 5-fold cross-validated AUC of WCP's domain classifier (source 0, target 1)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([X_src, X_tgt])
    d = np.r_[np.zeros(len(X_src)), np.ones(len(X_tgt))]
    oof = np.empty(len(d))
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=int(seed) % (2 ** 32))
    for tr, te in folds.split(X, d):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=0))
        clf.fit(X[tr], d[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(d, oof))


def trial_signals(conf_fit, conf_ad, ent_fit, ent_ad, X_fit, X_ad, sizes: dict, fold_seed: int) -> dict:
    """S1 to S5 of one trial. sizes = {'lac': (mean size fitting half, adaptation half), 'aps': (...)}."""
    out = {"S1": float(np.mean(conf_fit) - np.mean(conf_ad)),
           "S2": float(np.mean(ent_ad) - np.mean(ent_fit)),
           "S3": cv_auc(X_fit, X_ad, fold_seed)}
    for key, sc in (("S4", "lac"), ("S5", "aps")):
        f, a = sizes[sc]
        out[key] = float((a - f) / f) if f > 0 else np.nan
    return out


def disagreement_rise(top_src: dict, top_tgt: dict, model, others, fit, ad) -> float:
    """S6 of one model in one trial: top_src[m] / top_tgt[m] are model m's top-1 labels on the source holdout and the
    target (same points, same order for every model)."""
    rise = [np.mean(top_tgt[model][ad] != top_tgt[k][ad]) - np.mean(top_src[model][fit] != top_src[k][fit])
            for k in others]
    return float(np.mean(rise)) if rise else np.nan
