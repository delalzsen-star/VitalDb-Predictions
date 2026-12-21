"""Building the model tables: leak-free features, the two outcomes, and the original (Version 1) table."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

TARGET = "death_inhosp"
OUT_DEATH = "In-hospital death"
OUT_COMBO = "Death or long stay"

# Columns that reveal the answer, or are IDs: never used as inputs
NEVER_USE = {"icu_days", "dis", "caseid", "subjectid", TARGET}

PREOP_BASE = ["age", "sex", "height", "weight", "bmi", "asa", "emop", "department", "optype", "dx",
              "opname", "approach", "position", "ane_type"]
INTRAOP_BASE = ["cormack", "airway", "tubesize", "dltubesize", "lmasize", "iv1", "iv2", "aline1", "aline2",
                "cline1", "cline2", "surgery_min", "anesthesia_min", "blood_loss_ml_per_kg",
                "urine_ml_per_kg_per_hr", "any_transfusion"]

# Version 1 (the first attempt) dropped these. "los_postop" and "los_icu" don't exist in the
# real table, so "icu_days" slipped through: that is the leak Version 2 fixes.
V1_DROP = ["caseid", "subjectid", "casestart", "caseend", "anestart", "aneend",
           "opstart", "opend", "adm", "dis", "los_postop", "los_icu", TARGET]


@dataclass
class Dataset:
    data: pd.DataFrame          # one row per surgery, with engineered and lab features
    X_pre: pd.DataFrame         # inputs known before surgery
    X_end: pd.DataFrame         # inputs known by the end of surgery
    X_asa: pd.DataFrame         # the ASA score alone (the baseline to beat)
    groups: np.ndarray          # patient IDs, so one patient's surgeries stay together
    outcomes: dict              # {outcome name: array of 0/1, NaN where unknown}
    long_stay_days: float       # cut-off for a "long stay" after surgery


def make_X(df, cols):
    """Numbers stay numbers; text columns become categories, with "missing" as its own category."""
    X = df[cols].copy()
    for c in X.columns:
        if not is_numeric_dtype(X[c]):
            as_num = pd.to_numeric(X[c], errors="coerce")
            if as_num.notna().sum() >= 0.95 * X[c].notna().sum() and X[c].notna().any():
                X[c] = as_num                                   # numbers stored as text
            else:
                X[c] = X[c].fillna("missing").astype(str)
                continue
        X[c] = X[c].astype(float)
    return X


def build_dataset(df_cases, df_labs, min_lab_coverage=0.10):
    """Leak-free features (only what is known by the end of surgery) and the two outcomes."""
    cases = df_cases.dropna(subset=[TARGET]).reset_index(drop=True).copy()
    cases[TARGET] = cases[TARGET].astype(int)

    # New features, all known by the end of surgery (times are in seconds)
    weight = cases["weight"].where(cases["weight"] > 0)
    anes_hours = ((cases["aneend"] - cases["anestart"]) / 3600).where(lambda h: h > 0)
    cases["surgery_min"] = (cases["opend"] - cases["opstart"]) / 60
    cases["anesthesia_min"] = anes_hours * 60
    cases["preop_days_in_hospital"] = -cases["adm"] / 86400
    cases["blood_loss_ml_per_kg"] = cases["intraop_ebl"] / weight
    cases["urine_ml_per_kg_per_hr"] = cases["intraop_uo"] / weight / anes_hours
    cases["any_transfusion"] = (cases[["intraop_rbc", "intraop_ffp"]].fillna(0).sum(axis=1) > 0).astype(int)

    # Labs, split by WHEN they were drawn (dt = seconds from the start of the case).
    # Labs drawn after the case ends are never used: that is the future.
    labs = df_labs[df_labs["caseid"].isin(cases["caseid"])].copy()
    labs["value"] = pd.to_numeric(labs["result"], errors="coerce")
    labs = (labs.dropna(subset=["dt", "value"])
                .merge(cases[["caseid", "anestart", "caseend"]], on="caseid")
                .sort_values(["caseid", "dt"]))
    is_pre = (labs["dt"] < labs["anestart"]) & (labs["dt"] >= -30 * 86400)   # up to 30 days before anesthesia
    is_or = (labs["dt"] >= labs["anestart"]) & (labs["dt"] <= labs["caseend"])  # in the operating room
    lab_pre = labs[is_pre].groupby(["caseid", "name"])["value"].last().unstack().add_prefix("lab_pre_last_")
    lab_or = labs[is_or].groupby(["caseid", "name"])["value"].agg(["min", "max", "last"]).unstack()
    lab_or.columns = [f"lab_or_{stat}_{name}" for stat, name in lab_or.columns]
    lab_feats = lab_pre.join(lab_or, how="outer")
    lab_feats = lab_feats.loc[:, lab_feats.reindex(cases["caseid"]).notna().mean() >= min_lab_coverage]

    data = cases.join(lab_feats, on="caseid")
    data["lab_or_n_draws"] = data["caseid"].map(labs[is_or].groupby("caseid")["dt"].nunique()).fillna(0)

    def existing(cols):
        return [c for c in dict.fromkeys(cols) if c in data.columns]

    preop = existing(PREOP_BASE + [c for c in data.columns if c.startswith(("preop_", "lab_pre_"))])
    end_of_surgery = existing(preop + INTRAOP_BASE
                              + [c for c in data.columns if c.startswith(("intraop_", "lab_or_"))])
    assert not NEVER_USE & set(end_of_surgery), "a leaky column slipped in!"

    # Outcomes. These are ANSWERS, so they are never inputs.
    postop_days = ((data["dis"] - data["opend"]) / 86400).where(lambda d: d >= 0)
    death = data[TARGET].to_numpy().astype(float)
    long_stay_days = float(np.nanpercentile(postop_days[death == 0], 90))   # longest 10% of survivors' stays
    long_stay = np.where(postop_days.isna(), np.nan, (postop_days >= long_stay_days).astype(float))
    outcomes = {OUT_DEATH: death, OUT_COMBO: np.where(death == 1, 1.0, long_stay)}

    return Dataset(data=data, X_pre=make_X(data, preop), X_end=make_X(data, end_of_surgery),
                   X_asa=make_X(data, ["asa"]), groups=data["subjectid"].to_numpy(),
                   outcomes=outcomes, long_stay_days=long_stay_days)


def version1_table(df_cases, df_labs):
    """The original Version 1 table: all-time lab averages and icu_days included (leaky, kept for comparison).

    Returns (X, y, caseids), with rows in the same order as build_dataset().
    """
    cases = df_cases.dropna(subset=[TARGET]).reset_index(drop=True)
    labs = df_labs[df_labs["caseid"].isin(cases["caseid"])].copy()
    labs["result_num"] = pd.to_numeric(labs["result"], errors="coerce")
    wide = labs.pivot_table(index="caseid", columns="name", values="result_num", aggfunc="mean").add_prefix("lab_")
    wide = wide.loc[:, wide.isna().mean() <= 0.80]
    df = cases.merge(wide, left_on="caseid", right_index=True, how="left")
    y = df[TARGET].astype(int).to_numpy()
    X = df.drop(columns=[c for c in V1_DROP if c in df.columns])
    return X, y, df["caseid"].to_numpy()


def summary_lines(ds):
    lines = [f"{len(ds.data):,} surgeries | {ds.data['subjectid'].nunique():,} patients",
             f"Pre-op features: {ds.X_pre.shape[1]} | End-of-surgery features: {ds.X_end.shape[1]}",
             f"'Long stay' = {ds.long_stay_days:.0f}+ days in hospital after surgery (longest 10% of survivors)"]
    for name, yv in ds.outcomes.items():
        lines.append(f"{name}: {int(np.nansum(yv))} events in {(~np.isnan(yv)).sum():,} cases ({np.nanmean(yv):.1%})")
    return lines
