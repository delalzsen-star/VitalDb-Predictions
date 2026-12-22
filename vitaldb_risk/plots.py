"""Result figures. Every function returns a matplotlib figure."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve

from .evaluate import ASA, BEDSIDE, PREOP_GB
from .features import OUT_COMBO, OUT_DEATH
from .labels import nice
from .stats import net_benefit

STYLE = {  # colour-blind-safe colours, each line with its own dash pattern
    "Gradient boosting": dict(color="#0072B2", ls="-", lw=2.2),
    "Logistic regression": dict(color="#009E73", ls="-.", lw=1.6),
    "Random forest": dict(color="#D55E00", ls=(0, (3, 1, 1, 1)), lw=1.6),
    "SVM": dict(color="#56B4E9", ls=(0, (1, 1)), lw=1.8),
    PREOP_GB: dict(color="#E69F00", ls="--", lw=1.6),
    BEDSIDE: dict(color="#CC79A7", ls="-", lw=1.6, marker="^", ms=4),
    ASA: dict(color="#555555", ls=":", lw=1.6, marker="o", ms=4),
}
THRESHOLDS = {OUT_DEATH: np.arange(0.0025, 0.1001, 0.0025), OUT_COMBO: np.arange(0.01, 0.401, 0.01)}


def apply_style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def bedside_score_chart(by_score):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col, label in [(axes[0], "death_rate", "In-hospital deaths (%)"),
                           (axes[1], "combo_rate", "Death or long stay (%)")]:
        ax.bar(range(len(by_score)), 100 * by_score[col], color="#CC79A7")
        ax.set_xticks(range(len(by_score)))
        ax.set_xticklabels([f"{s}\n(n={n:,})" for s, n in zip(by_score.index, by_score["Patients"])])
        ax.set(xlabel="Bedside score (points)", ylabel=label)
    rising = by_score["death_rate"].is_monotonic_increasing and by_score["combo_rate"].is_monotonic_increasing
    axes[0].set_title("Risk rises with every step up the bedside score" if rising else "Risk by bedside score")
    fig.tight_layout()
    return fig


def roc_and_decision_curves(res):
    """Top row: ROC curves (ranking). Bottom row: decision curves (is the model worth using?)."""
    fig, axes = plt.subplots(2, len(res), figsize=(5 * len(res), 8.5), squeeze=False)
    for col, (name, R) in enumerate(res.items()):
        yv = R["y"]
        ax = axes[0, col]
        for model_name, s in R["risks"].items():
            fpr, tpr, _ = roc_curve(yv, s)
            ax.plot(fpr, tpr, label=f"{model_name} ({roc_auc_score(yv, s):.2f})", **STYLE.get(model_name, {}))
        ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=1)
        ax.set(xlabel="Wrongly flagged (false positive rate)", ylabel="Events caught (true positive rate)",
               title=f"{name}: ranking ({yv.sum()} events in {len(yv):,})")
        ax.legend(title="AUROC", loc="lower right", fontsize=8)

        ax = axes[1, col]
        t = THRESHOLDS.get(name, np.arange(0.01, 0.401, 0.01))
        nb_all = 100 * net_benefit(yv, np.ones(len(yv)), t)
        shown = [R["best"]] + [n for n in (BEDSIDE, ASA) if n in R["risks"]]
        lines = {n: 100 * net_benefit(yv, R["risks"][n], t) for n in shown}
        for n, nb in lines.items():
            ax.plot(100 * t, nb, label=n, **{**STYLE.get(n, {}), "marker": None})
        ax.plot(100 * t, nb_all, color="#999999", lw=1, ls="--", label="Flag everyone")
        ax.axhline(0, color="black", lw=0.8, label="Flag no one")
        top = max(max(nb.max() for nb in lines.values()), nb_all.max())
        if top > 0:
            ax.set_ylim(-0.25 * top, 1.15 * top)
        ax.set(xlabel="Risk at which a doctor would act (%)",
               ylabel="Net benefit per 100 patients (higher = better)", title=f"{name}: usefulness")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def calibration_chart(cal, best_name, total_deaths):
    share_top = cal["deaths"].iloc[-1] / total_deaths
    x = cal["group"].astype(int)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(x, 100 * cal["observed"],
                yerr=[100 * (cal["observed"] - cal["ci_low"]), 100 * (cal["ci_high"] - cal["observed"])],
                fmt="o", color="black", capsize=3, label="Actual death rate (95% CI)")
    ax.plot(x, 100 * cal["predicted"], "s--", color="#0072B2", mfc="white", label=f"Predicted by {best_name}")
    ax.set(xticks=range(1, len(cal) + 1), xlabel="Risk group (1 = lowest 10% of predicted risk, 10 = highest 10%)",
           ylabel="In-hospital deaths (%)", title=f"{share_top:.0%} of all deaths fall in the highest-risk 10% of patients")
    ax.legend(loc="upper left")
    ax.margins(x=0.04)
    fig.tight_layout()
    return fig


def confusion_matrices(y, flag_sets, n_flagged):
    ncols = 3
    nrows = int(np.ceil(len(flag_sets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.4 * nrows), squeeze=False)
    for ax, (name, flagged) in zip(axes.ravel(), flag_sets.items()):
        cm = confusion_matrix(y, flagged.astype(int), labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        ConfusionMatrixDisplay(cm, display_labels=["Survived", "Died"]).plot(ax=ax, cmap="Blues", colorbar=False,
                                                                             values_format=",d")
        ax.set_title(f"{name}: caught {tp} of {tp + fn} deaths", fontsize=9)
        ax.set(xlabel="Predicted", ylabel="Actual")
    for ax in axes.ravel()[len(flag_sets):]:
        ax.set_visible(False)
    fig.suptitle(f"Each rule flags {n_flagged:,} of {len(y):,} patients (the same number as ASA 3 or higher)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def importance_chart(importance, model_name, outcome=OUT_DEATH, n=15):
    top = importance.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([nice(c) for c in top.index], top["mean_auroc_drop"], xerr=top["sd_across_folds"],
            color="#0072B2", ecolor="#555555", capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Drop in AUROC when shuffled (mean ± SD, 5 folds)",
           title=f"Top {n} features the {model_name} model relies on ({outcome.lower()})")
    fig.tight_layout()
    return fig


def fairness_chart(fairness, res, outcome=OUT_COMBO):
    """AUROC by subgroup for one outcome (the one with more events, so its subgroups can be scored)."""
    R = res[outcome]
    scored = fairness[fairness["Outcome"] == outcome].dropna(subset=["AUROC"]).iloc[::-1].reset_index(drop=True)
    overall = roc_auc_score(R["y"], R["risks"][R["best"]])
    fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(scored) + 1.4))
    ax.errorbar(scored["AUROC"], range(len(scored)),
                xerr=[scored["AUROC"] - scored["CI low"], scored["CI high"] - scored["AUROC"]],
                fmt="o", color="#0072B2", ecolor="#555555", capsize=3)
    ax.axvline(overall, color="black", ls="--", lw=1)
    ax.text(overall, len(scored) - 0.4, f" overall {overall:.2f}", fontsize=9, va="bottom")
    ax.set_yticks(range(len(scored)))
    ax.set_yticklabels([f"{g}: {s} (n={c:,}, {e} events)" for g, s, c, e in
                        zip(scored["Group"], scored["Subgroup"], scored["Cases"], scored["Events"])])
    title = (f"AUROC by subgroup: {scored['AUROC'].min():.2f}-{scored['AUROC'].max():.2f} ({outcome.lower()})"
             if len(scored) else f"AUROC by subgroup ({outcome.lower()})")
    ax.set(xlabel="AUROC (95% CI)", ylim=(-0.6, max(len(scored), 1) - 0.1), title=title)
    fig.tight_layout()
    return fig
