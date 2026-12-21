"""Exploring the data: one patient's timeline, lab trends, and cohort-wide lab plots.

Cleaned-up versions of the exploration cells in the original notebook. Every function returns the
matplotlib figure instead of showing it, so it works in a notebook (the figure displays) and in a
script (save it with fig.savefig).
"""
import math

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from .data import DRUG_MAP, LAB_MAP

PHASE_COLORS = {"Preoperative": "#7b1fa2", "Intraoperative": "#d32f2f", "Postoperative": "#00796b"}
META_COLS = ["caseid", "subjectid", "age", "sex", "bmi", "asa", "department", "optype", "opname", "approach", "ane_type"]
TIME_COLS = ["casestart", "anestart", "opstart", "opend", "aneend", "caseend", "adm", "dis"]
BOLUS_COLS = ["intraop_ppf", "intraop_mdz", "intraop_ftn", "intraop_rocu", "intraop_eph", "intraop_phe"]


def _to(seconds, divisor):
    return seconds / divisor if pd.notna(seconds) else None


def _shade_windows(ax, ts, divisor, alpha=(0.5, 0.6), labels=True):
    """Shade the anesthesia and surgery windows and mark the start of the recording."""
    a0, a1 = _to(ts.get("anestart"), divisor), _to(ts.get("aneend"), divisor)
    o0, o1 = _to(ts.get("opstart"), divisor), _to(ts.get("opend"), divisor)
    if a0 is not None and a1 is not None:
        ax.axvspan(a0, a1, color="#e3f2fd", alpha=alpha[0], zorder=1, label="Anesthesia" if labels else None)
    if o0 is not None and o1 is not None:
        ax.axvspan(o0, o1, color="#bbdefb", alpha=alpha[1], zorder=1, label="Surgery" if labels else None)
    ax.axvline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.6, zorder=2)


def build_case_timeline(caseid, df_cases, df_labs, df_trks=None, load_drugs=True):
    """Everything about one surgery: static facts, time-stamped labs, and drug-pump infusion rates.

    Drug infusions are downloaded with the `vitaldb` package (needs internet); pass load_drugs=False to skip.
    """
    row = df_cases.loc[df_cases["caseid"] == caseid].iloc[0]

    postop = row.reindex(["icu_days", "death_inhosp"]).dropna().to_dict()
    if pd.notna(row.get("dis")) and pd.notna(row.get("opend")):
        postop["los_postop_days"] = round((row["dis"] - row["opend"]) / 86400.0, 2)
    static = {
        "meta": row.reindex(META_COLS).to_dict(),
        "timestamps_sec": row.reindex(TIME_COLS).to_dict(),
        "preop": row[[c for c in df_cases.columns if c.startswith("preop_")]].dropna().to_dict(),
        "intraop_summary": row[[c for c in df_cases.columns if c.startswith("intraop_")]].dropna().to_dict(),
        "postop": postop,
    }

    # Label each lab draw by the phase of care it came from
    labs = df_labs.loc[df_labs["caseid"] == caseid].copy()
    anestart = row["anestart"] if pd.notna(row.get("anestart")) else 0
    aneend = row["aneend"] if pd.notna(row.get("aneend")) else row.get("caseend", 0)
    labs["phase"] = np.select([labs["dt"] < anestart, labs["dt"] <= aneend],
                              ["Preoperative", "Intraoperative"], "Postoperative")
    labs["dt_min"] = labs["dt"] / 60.0
    labs["label"] = labs["name"].map(LAB_MAP).fillna(labs["name"])
    labs = labs.sort_values("dt").reset_index(drop=True)

    # Continuous drug-pump rates (Orchestra/*_RATE tracks), one value every 10 seconds
    drugs = pd.DataFrame()
    if load_drugs and df_trks is not None:
        rate_tracks = [t for t in df_trks.loc[df_trks["caseid"] == caseid, "tname"]
                       if t.startswith("Orchestra/") and t.endswith("_RATE")]
        if rate_tracks:
            import vitaldb
            drugs = pd.DataFrame(vitaldb.load_case(caseid, rate_tracks, interval=10), columns=rate_tracks)
            drugs["time_sec"] = np.arange(len(drugs)) * 10
            drugs["time_min"] = drugs["time_sec"] / 60.0
            active = [c for c in rate_tracks if (drugs[c].fillna(0) > 0).any()]
            drugs = drugs[["time_sec", "time_min"] + active].rename(columns=DRUG_MAP)

    return {"caseid": caseid, "static": static, "labs": labs, "drugs": drugs}


def plot_case_timecourse(case, or_window_only=True, figsize=(15, 8)):
    """Drug infusions (top) and lab draws (bottom) along one surgery's timeline, in minutes."""
    meta, ts = case["static"]["meta"], case["static"]["timestamps_sec"]
    boluses, labs, drugs = case["static"]["intraop_summary"], case["labs"], case["drugs"]
    t_caseend = _to(ts.get("caseend"), 60) or 0

    fig, (ax_drug, ax_lab) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                          gridspec_kw={"height_ratios": [1.1, 1.3]})
    _shade_windows(ax_drug, ts, 60)
    _shade_windows(ax_lab, ts, 60, labels=False)

    drug_cols = [c for c in drugs.columns if c not in ("time_sec", "time_min")]
    if drug_cols:
        for col in drug_cols:
            rate = drugs[col].fillna(0)
            ax_drug.plot(drugs["time_min"], rate, linewidth=2, label=col)
            ax_drug.fill_between(drugs["time_min"], rate, alpha=0.15)
        ax_drug.legend(loc="upper left", fontsize=9)
    else:
        ax_drug.text(0.5, 0.5, "No continuous pump infusions recorded", transform=ax_drug.transAxes,
                     ha="center", va="center", color="gray")
    ax_drug.set_ylabel("Infusion rate (mL/h)")

    # Total bolus doses have no time stamps, so they go in a note
    bolus_text = [f"{k.replace('intraop_', '').upper()}: {boluses[k]:g}"
                  for k in BOLUS_COLS if boluses.get(k, 0) > 0]
    if bolus_text:
        ax_drug.text(0.99, 0.94, "Total boluses during surgery (untimed):\n" + " | ".join(bolus_text),
                     transform=ax_drug.transAxes, ha="right", va="top", fontsize=8.5,
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff9c4", edgecolor="#fbc02d", alpha=0.9))
    ax_drug.set_title(f"Case {meta['caseid']} | {meta['opname']} ({meta['department']}) | "
                      f"{meta['sex']}, {meta['age']:g} y, ASA {meta['asa']:g}", fontsize=12, fontweight="bold")
    ax_drug.grid(True, linestyle=":", alpha=0.5)

    if not labs.empty:
        shown = labs if not or_window_only else labs[(labs["dt_min"] >= -15) & (labs["dt_min"] <= t_caseend + 15)]
        nudge = t_caseend * 0.008 if or_window_only else 1.5
        for t_min, batch in shown.groupby("dt_min"):
            color = PHASE_COLORS.get(batch["phase"].iloc[0], "#333333")
            ax_lab.axvline(t_min, color=color, linestyle="-.", linewidth=1.1, alpha=0.7)
            heights = np.linspace(0.92, 0.08, len(batch)) if len(batch) > 1 else [0.5]
            for y_pos, (_, r) in zip(heights, batch.iterrows()):   # stack tests drawn at the same time
                ax_lab.scatter(t_min, y_pos, color=color, s=30, zorder=4)
                ax_lab.text(t_min + nudge, y_pos, f"{r['label']}: {r['result']}", fontsize=8, va="center",
                            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor=color, alpha=0.85, lw=0.7))
        ax_lab.legend(handles=[mpatches.Patch(color=c, label=f"{p} labs") for p, c in PHASE_COLORS.items()],
                      loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8.5)
    else:
        ax_lab.text(0.5, 0.5, "No lab results recorded for this case", transform=ax_lab.transAxes,
                    ha="center", va="center", color="gray")
    ax_lab.set(ylim=(0, 1), yticks=[], ylabel="Lab draws", xlabel="Time from start of recording (minutes)")
    ax_lab.grid(True, axis="x", linestyle=":", alpha=0.5)
    if or_window_only:
        ax_lab.set_xlim(-15, t_caseend + 30)
    fig.tight_layout()
    return fig


def plot_lab_trends(case, lab_names=None, min_points=2, or_window_only=False, time_unit="hours",
                    ncols=3, size_per_plot=(4.8, 2.8)):
    """One small line plot per lab test for one surgery, coloured by phase of care. Returns None if nothing to plot."""
    meta, ts = case["static"]["meta"], case["static"]["timestamps_sec"]
    labs = case["labs"].copy()
    labs["result"] = pd.to_numeric(labs["result"], errors="coerce")
    labs = labs.dropna(subset=["dt", "result"])
    divisor = 3600.0 if time_unit == "hours" else 60.0
    labs["t"] = labs["dt"] / divisor
    if or_window_only:
        pad = 0.25 if time_unit == "hours" else 15.0
        labs = labs[(labs["t"] >= -pad) & (labs["t"] <= (_to(ts.get("caseend"), divisor) or 0) + pad)]
    if lab_names is not None:
        labs = labs[labs["name"].isin(lab_names)]
    counts = labs.groupby("name").size()
    keep = counts[counts >= min_points].sort_values(ascending=False).index.tolist()   # most-measured first
    if not keep:
        print(f"Case {meta['caseid']}: no labs with at least {min_points} values in this window.")
        return None

    ncols = min(ncols, len(keep))
    nrows = math.ceil(len(keep) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size_per_plot[0] * ncols, size_per_plot[1] * nrows),
                             sharex=True, squeeze=False)
    for ax, code in zip(axes.ravel(), keep):
        sub = labs[labs["name"] == code].sort_values("t")
        _shade_windows(ax, ts, divisor, alpha=(0.6, 0.65), labels=False)
        ax.plot(sub["t"], sub["result"], color="#455a64", linewidth=1.6, alpha=0.85, zorder=3)
        for phase, color in PHASE_COLORS.items():
            p = sub[sub["phase"] == phase]
            ax.scatter(p["t"], p["result"], color=color, s=36, edgecolor="white", linewidth=0.6, zorder=4)
        ax.set_title(sub["label"].iloc[0], fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
    for ax in axes.ravel()[len(keep):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel(f"Time from start of recording ({time_unit})", fontsize=9)

    handles = ([Line2D([0], [0], marker="o", color="#455a64", markerfacecolor=c, markersize=7, label=p)
                for p, c in PHASE_COLORS.items()]
               + [mpatches.Patch(color="#e3f2fd", label="Anesthesia"), mpatches.Patch(color="#bbdefb", label="Surgery")])
    fig.suptitle(f"Case {meta['caseid']} lab trends | {meta['opname']} ({meta['sex']}, {meta['age']:g} y, "
                 f"ASA {meta['asa']:g})", fontsize=12.5, fontweight="bold", y=1.01)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def detect_scale(values, min_orders=2.0):
    """'log', 'symlog' or 'linear': log scales when positive values span at least `min_orders` powers of 10."""
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    pos = vals[vals > 0]
    if len(pos) < 2 or np.log10(pos.max() / pos.min()) < min_orders:
        return "linear"
    return "log" if (vals > 0).all() else "symlog"


def _axis_limits(values, scale):
    s = values.dropna()
    if scale == "log":
        return s[s > 0].min() * 0.75, s.max() * 1.4
    if scale == "symlog":
        return (0 if s.min() >= 0 else s.min() * 1.2), s.max() * 1.4
    return (0 if s.min() >= 0 else s.min() * 1.08), s.max() * 1.08


def plot_cohort_lab_timeseries(df_labs, lab_names=None, top_n=9, window_hours=(-24, 72), max_trajectories=None,
                               min_orders_log=2.0, ncols=3, size_per_plot=(5.0, 3.2), seed=42):
    """Every patient's lab values over time (faint lines) with the cohort median and middle 50%."""
    labs = df_labs.copy()
    labs["result"] = pd.to_numeric(labs["result"], errors="coerce")
    labs = labs.dropna(subset=["dt", "result"])
    labs["t_hr"] = labs["dt"] / 3600.0
    if window_hours is not None:
        labs = labs[labs["t_hr"].between(*window_hours)]
    if lab_names is None:
        lab_names = labs["name"].value_counts().head(top_n).index.tolist()

    ncols = min(ncols, len(lab_names))
    nrows = math.ceil(len(lab_names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size_per_plot[0] * ncols, size_per_plot[1] * nrows),
                             sharex=True, squeeze=False)
    rng = np.random.default_rng(seed)
    for ax, code in zip(axes.ravel(), lab_names):
        sub = labs[labs["name"] == code].sort_values(["caseid", "t_hr"])
        if sub.empty:
            ax.set_visible(False)
            continue
        traj = sub
        ids = sub["caseid"].unique()
        if max_trajectories is not None and len(ids) > max_trajectories:
            traj = sub[sub["caseid"].isin(rng.choice(ids, size=max_trajectories, replace=False))]
        segments = [g[["t_hr", "result"]].to_numpy() for _, g in traj.groupby("caseid", sort=False) if len(g) >= 2]
        if segments:
            ax.add_collection(LineCollection(segments, colors="#37474f", linewidths=0.5, alpha=0.06, zorder=1))
        ax.scatter(traj["t_hr"], traj["result"], s=4, color="#37474f", alpha=0.05, edgecolors="none", zorder=1)

        # Cohort median and interquartile range in 35 time bins (bins with fewer than 5 values are skipped)
        stats = pd.DataFrame()
        if sub["t_hr"].nunique() > 1:                     # all draws at one moment: no band to draw
            edges = np.linspace(sub["t_hr"].min(), sub["t_hr"].max(), 35)
            binned = sub.assign(t_bin=pd.cut(sub["t_hr"], bins=edges, include_lowest=True))
            stats = (binned.groupby("t_bin", observed=True)
                           .agg(t_mid=("t_hr", "median"), q25=("result", lambda s: s.quantile(0.25)),
                                med=("result", "median"), q75=("result", lambda s: s.quantile(0.75)),
                                n=("result", "size"))
                           .query("n >= 5"))
        if not stats.empty:
            ax.fill_between(stats["t_mid"], stats["q25"], stats["q75"], color="#1976d2", alpha=0.25, zorder=2)
            ax.plot(stats["t_mid"], stats["med"], color="#d32f2f", linewidth=1.8, zorder=3)

        scale = detect_scale(sub["result"], min_orders_log)
        if scale == "log":
            ax.set_yscale("log")
        elif scale == "symlog":
            ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(*_axis_limits(sub["result"], scale))
        ax.axvline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.6, zorder=4)
        tag = f" [{scale}]" if scale != "linear" else ""
        ax.set_title(f"{LAB_MAP.get(code, code)}{tag} (n={sub['caseid'].nunique():,})", fontsize=9.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)
    for ax in axes.ravel()[len(lab_names):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("Time from start of recording (hours)", fontsize=9)
    fig.suptitle("Lab values for all patients (faint = one patient, red = median, blue = middle 50%)",
                 fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_cohort_lab_pairplot(df_labs, lab_names=None, top_n=6, agg="median", min_orders_log=2.0, corner=True):
    """One point per surgery (its median value of each lab): histograms on the diagonal, scatter plots elsewhere."""
    import seaborn as sns

    labs = df_labs.copy()
    labs["result"] = pd.to_numeric(labs["result"], errors="coerce")
    labs = labs.dropna(subset=["result"])
    if lab_names is None:
        lab_names = labs["name"].value_counts().head(top_n).index.tolist()
    wide = labs[labs["name"].isin(lab_names)].pivot_table(index="caseid", columns="name", values="result", aggfunc=agg)
    wide = wide[[c for c in lab_names if c in wide.columns]].rename(columns=lambda c: LAB_MAP.get(c, c))

    scales = {c: detect_scale(wide[c], min_orders_log) for c in wide.columns}
    limits = {c: _axis_limits(wide[c], scales[c]) for c in wide.columns}

    def set_scale(ax, axis, scale):
        if scale == "log":
            getattr(ax, f"set_{axis}scale")("log")
        elif scale == "symlog":
            getattr(ax, f"set_{axis}scale")("symlog", linthresh=1.0)

    def diag_hist(x, **_):
        ax = plt.gca()
        style = dict(bins=30, color="#1976d2", alpha=0.75, edgecolor="white", linewidth=0.4, ax=ax)
        if scales[x.name] == "log":
            sns.histplot(x=x[x > 0], log_scale=True, **style)
        else:
            sns.histplot(x=x, **style)
            set_scale(ax, "x", scales[x.name])
        ax.set_xlim(limits[x.name])

    def offdiag_scatter(x, y, **_):
        ax = plt.gca()
        ax.scatter(x, y, s=8, alpha=0.18, color="#37474f", edgecolors="none")
        set_scale(ax, "x", scales[x.name])
        set_scale(ax, "y", scales[y.name])
        ax.set_xlim(limits[x.name])
        ax.set_ylim(limits[y.name])
        ax.grid(True, linestyle=":", alpha=0.4)

    g = sns.PairGrid(wide, corner=corner, height=2.5, diag_sharey=False)
    g.map_diag(diag_hist)
    g.map_offdiag(offdiag_scatter)
    for i, col in enumerate(wide.columns):
        tag = f"\n[{scales[col]}]" if scales[col] != "linear" else ""
        g.axes[-1, i].set_xlabel(f"{col}{tag}", fontsize=9, fontweight="bold")
        if g.axes[i, 0] is not None:
            g.axes[i, 0].set_ylabel(f"{col}{tag}", fontsize=9, fontweight="bold")
    g.figure.suptitle(f"Lab values per surgery ({agg} of each patient's draws)", fontsize=12.5, fontweight="bold", y=1.02)
    g.figure.tight_layout()
    return g.figure
