"""Scores, confidence intervals, the AI-vs-ASA test, net benefit and flagging rules."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

SEED = 42


def _boot_indices(y, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            yield i


def ci95(metric, y, s, n_boot=1000):
    """95% bootstrap confidence interval: re-sample the patients 1,000 times."""
    return np.percentile([metric(y[i], s[i]) for i in _boot_indices(y, n_boot)], [2.5, 97.5])


def compare_auroc(y, s_new, s_old, n_boot=1000):
    """Paired bootstrap of AUROC(new) - AUROC(old), on the same re-sampled patients.

    Returns (difference, low, high).
    """
    diffs = [roc_auc_score(y[i], s_new[i]) - roc_auc_score(y[i], s_old[i]) for i in _boot_indices(y, n_boot)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return roc_auc_score(y, s_new) - roc_auc_score(y, s_old), lo, hi


def verdict(lo, hi, new, old):
    if lo > 0:
        return f"{new} is clearly better than {old}"
    if hi < 0:
        return f"{old} is clearly better than {new}"
    return "No clear difference (95% range includes 0)"


def summarize(name, y, s):
    lo1, hi1 = ci95(roc_auc_score, y, s)
    lo2, hi2 = ci95(average_precision_score, y, s)
    return {"Model": name,
            "AUROC": round(roc_auc_score(y, s), 3), "AUROC 95% CI": f"{lo1:.3f}-{hi1:.3f}",
            "AUPRC": round(average_precision_score(y, s), 3), "AUPRC 95% CI": f"{lo2:.3f}-{hi2:.3f}",
            "Brier": round(brier_score_loss(y, s), 4)}


def net_benefit(y, p, thresholds):
    """Decision-curve net benefit: true positives minus false positives weighted by the threshold odds."""
    n = len(y)
    return np.array([((p >= t) & (y == 1)).sum() / n - ((p >= t) & (y == 0)).sum() / n * t / (1 - t)
                     for t in thresholds])


def wilson_ci(k, n, z=1.96):
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def top_n(score, n):
    """Flag the n patients with the highest score."""
    flag = np.zeros(len(score), dtype=bool)
    flag[np.argsort(-score)[:n]] = True
    return flag


def flag_summary(y, rule, flagged):
    caught = int((flagged & (y == 1)).sum())
    return {"Flagging rule": rule, "Patients flagged": f"{flagged.mean():.1%}",
            "Deaths caught": f"{caught} of {y.sum()} ({caught / y.sum():.0%})",
            "Flagged who died": f"{caught / max(flagged.sum(), 1):.1%}"}


def confusion_metrics(y, flagged):
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    tn = int((~flagged & (y == 0)).sum())
    return {"Accuracy": (tp + tn) / len(y), "Sensitivity (deaths caught)": tp / max(tp + fn, 1),
            "Specificity": tn / max(tn + fp, 1), "Precision": tp / max(tp + fp, 1),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1), "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def risk_level(p, cut_elevated, cut_high, average):
    """'High', 'Elevated' or 'Low'.

    High = among the riskiest 5% of patients AND at least twice the average risk.
    Elevated = among the riskiest 20% AND above the average risk.
    The second condition matters for rare outcomes such as death, where most patients get a risk near zero,
    so even the riskiest 5% can start below the average.
    """
    if p >= max(cut_high, 2 * average):
        return "High"
    if p >= max(cut_elevated, average):
        return "Elevated"
    return "Low"
