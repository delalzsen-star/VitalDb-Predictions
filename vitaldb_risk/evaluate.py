"""The experiments: AI vs. ASA, the bedside score, the leak check, flagging rules, importance and fairness."""
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .bedside import checklist, cross_validated_probs, derive_points, score_table
from .features import OUT_COMBO, OUT_DEATH, make_X, version1_table
from .labels import nice
from .models import AI_MODELS, SEED, cv_risk, make_pipeline
from .stats import (ci95, compare_auroc, confusion_metrics, flag_summary, risk_level, summarize, top_n, verdict,
                    wilson_ci)

ASA = "ASA score alone"
PREOP_GB = "Gradient boosting, pre-op data only"
BEDSIDE = "Bedside score"


def compare_with_asa(ds, models=AI_MODELS, log=print):
    """Step 3: every model and the ASA baseline on both outcomes, with the paired AI-vs-ASA test.

    Returns (res, results table, verdict table). res[outcome] holds mask, y, risks, fitted models and the best model.
    """
    res, rows, verdict_rows = {}, [], []
    for name, y_all in ds.outcomes.items():
        m = ~np.isnan(y_all)
        yv, gv = y_all[m].astype(int), ds.groups[m]
        risks, fitted = {}, {}
        risks[ASA], _ = cv_risk(ds.X_asa.loc[m], yv, gv, "Logistic regression")
        for model_name in models:
            risks[model_name], fitted[model_name] = cv_risk(ds.X_end.loc[m], yv, gv, model_name)
            if log:
                log(f"  {name}: {model_name} done")
        risks[PREOP_GB], _ = cv_risk(ds.X_pre.loc[m], yv, gv, "Gradient boosting")
        best = max(models, key=lambda k: roc_auc_score(yv, risks[k]))
        res[name] = dict(mask=m, y=yv, risks=risks, fitted=fitted, best=best)

        for model_name, s in risks.items():
            rows.append({"Outcome": name, **summarize(model_name, yv, s)})
        d, lo, hi = compare_auroc(yv, risks[best], risks[ASA])
        verdict_rows.append({"Outcome": name, "Events": f"{yv.sum()} of {len(yv):,}",
                             "Comparison": f"{best} vs ASA", "AUROC difference": f"{d:+.3f}",
                             "95% range": f"{lo:+.3f} to {hi:+.3f}", "Verdict": verdict(lo, hi, "AI", "ASA")})
    return res, pd.DataFrame(rows), pd.DataFrame(verdict_rows)


def bedside_evaluation(ds, res):
    """Step 4: build the checklist with cross-validation, test it against ASA, then build the final card.

    Adds the bedside score's risks to `res`. Returns (B, points, score card, test table, table by score group).
    """
    B = checklist(ds.data)
    probs = cross_validated_probs(B, ds.outcomes, OUT_COMBO, ds.groups, ds.outcomes[OUT_DEATH].astype(int))
    rows = []
    for name, R in res.items():
        s = probs[name][R["mask"]]
        R["risks"][BEDSIDE] = s
        d, lo, hi = compare_auroc(R["y"], s, R["risks"][ASA])
        rows.append({"Outcome": name, **summarize(BEDSIDE, R["y"], s),
                     "vs ASA": f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})", "Verdict": verdict(lo, hi, BEDSIDE, "ASA")})
    points = derive_points(B, ds.outcomes[OUT_COMBO])          # the final checklist, from all patients
    card = points[points > 0].sort_values(ascending=False).rename("Points").to_frame()
    by_score = score_table(B, points, ds.outcomes[OUT_DEATH], ds.outcomes[OUT_COMBO])
    return B, points, card, pd.DataFrame(rows), by_score


def leakage_check(df_cases, df_labs, ds, res):
    """Step 5: the original Version 1 table (leaky) vs. the fixed one, same model and same cross-validation."""
    X_v1_raw, y_v1, caseids = version1_table(df_cases, df_labs)
    assert (caseids == ds.data["caseid"].to_numpy()).all(), "Version 1 rows are not in the same order"
    X_v1 = make_X(X_v1_raw, list(X_v1_raw.columns))
    R = res[OUT_DEATH]
    versions = {"V1: original (icu_days + labs from the whole stay)": X_v1,
                "V1 without icu_days (labs from the whole stay)": X_v1.drop(columns=["icu_days"], errors="ignore")}
    rows = []
    for label, Xv in versions.items():
        r, _ = cv_risk(Xv, R["y"], ds.groups, "Gradient boosting")
        rows.append({"Version": label, "AUROC": round(roc_auc_score(R["y"], r), 3),
                     "AUPRC": round(average_precision_score(R["y"], r), 3)})
    fixed = R["risks"]["Gradient boosting"] if "Gradient boosting" in R["risks"] else R["risks"][R["best"]]
    rows.append({"Version": "V2: fixed (end-of-surgery data only)", "AUROC": round(roc_auc_score(R["y"], fixed), 3),
                 "AUPRC": round(average_precision_score(R["y"], fixed), 3)})
    return pd.DataFrame(rows)


def calibration_table(y, risk, n_groups=10):
    """Step 7: predicted vs. actual death rate in 10 equal-sized risk groups, with 95% Wilson intervals."""
    group = pd.qcut(pd.Series(risk).rank(method="first"), n_groups, labels=list(range(1, n_groups + 1)))
    cal = (pd.DataFrame({"group": group, "died": y, "predicted": risk})
             .groupby("group", observed=True)
             .agg(n=("died", "size"), deaths=("died", "sum"), observed=("died", "mean"), predicted=("predicted", "mean"))
             .reset_index())
    cal["ci_low"], cal["ci_high"] = wilson_ci(cal["deaths"].to_numpy(), cal["n"].to_numpy())
    return cal


def asa_values(ds):
    asa = pd.to_numeric(ds.data["asa"], errors="coerce")
    return asa.fillna(asa.median()).to_numpy()


def flagging_rules(ds, res, models=AI_MODELS):
    """Step 7: who gets flagged? Every rule flags the same number of patients as 'ASA 3 or higher'.

    Returns (flag table, {rule: flagged array}, confusion-matrix metrics table, number flagged).
    """
    R = res[OUT_DEATH]
    y, best = R["y"], R["best"]
    risk = R["risks"][best]
    asa = asa_values(ds)[R["mask"]]
    n_asa3 = int((asa >= 3).sum())
    flags = pd.DataFrame([
        flag_summary(y, "ASA 3 or higher", asa >= 3),
        flag_summary(y, f"{best}: same number of patients as ASA 3+", top_n(risk, n_asa3)),
        flag_summary(y, "Bedside score: same number of patients as ASA 3+", top_n(R["risks"][BEDSIDE], n_asa3)),
        flag_summary(y, f"{best}: highest 5% of risk", top_n(risk, int(0.05 * len(y)))),
        flag_summary(y, f"{best}: highest 10% of risk", top_n(risk, int(0.10 * len(y)))),
    ])
    flag_sets = {"ASA 3 or higher": asa >= 3}
    for name in list(models) + [BEDSIDE]:
        flag_sets[name] = top_n(R["risks"][name], n_asa3)
    cm_table = pd.DataFrame([{"Rule": name, **confusion_metrics(y, f)} for name, f in flag_sets.items()])
    return flags, flag_sets, cm_table, n_asa3


def borrow_strength(ds, res, models=("Random forest", "Gradient boosting"), n_splits=5, seed=SEED):
    """Step 4b: train on the common outcome (death or long stay), then judge on death.

    Only about 60 patients died, which is little to learn from; the bedside score learned from about 690
    death-or-long-stay events and ranked deaths best. This tests whether the AI can use the same trick.
    Same test as Step 3: the same patient-grouped folds, so every patient is scored by a model that never saw them.
    The scores rank patients; they are chances of death OR a long stay, not chances of death.
    """
    R = res[OUT_DEATH]
    y_death, m = R["y"], R["mask"]
    y_combo = ds.outcomes[OUT_COMBO][m]
    X, groups = ds.X_end.loc[m], ds.groups[m]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    R.setdefault("borrowed", {})
    rows = []
    for name in models:
        risk = np.zeros(len(y_death))
        for tr, te in cv.split(X, y_death, groups):
            tr = tr[~np.isnan(y_combo[tr])]                 # a few patients' stay length is unknown
            model = make_pipeline(X, name, seed).fit(X.iloc[tr], y_combo[tr].astype(int))
            risk[te] = model.predict_proba(X.iloc[te])[:, 1]
        R["borrowed"][name] = risk
        row = {k: v for k, v in summarize(f"{name}, trained on death or long stay", y_death, risk).items()
               if k != "Brier"}
        d, lo, hi = compare_auroc(y_death, risk, R["risks"][ASA])
        row["vs ASA"] = f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})"
        row["Verdict vs ASA"] = verdict(lo, hi, "This model", "ASA")
        if name in R["risks"]:
            d, lo, hi = compare_auroc(y_death, risk, R["risks"][name])
            row["vs same model trained on death"] = f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})"
        rows.append(row)
    return pd.DataFrame(rows)


SIMPLE = "Simple score (ASA + age + emergency)"


def simple_score_comparison(ds, res, n_boot=1000):
    """Step 4c: a fairer comparator than ASA alone, judged with the same folds and the same paired test.

    The simple score is a logistic regression on three facts every hospital records (ASA, age and whether
    the operation is an emergency), much like published simple scores such as SORT. Each available method is
    compared with it, so the table shows how much the AI and the bedside score add beyond a simple score.
    Run after Steps 3 and 4 (and 4b, if its models should be included).
    """
    X_simple = make_X(ds.data, ["asa", "age", "emop"])
    rows = []
    for name, R in res.items():
        y, m = R["y"], R["mask"]
        simple, _ = cv_risk(X_simple.loc[m], y, ds.groups[m], "Logistic regression")
        R["risks"][SIMPLE] = simple
        d, lo, hi = compare_auroc(y, simple, R["risks"][ASA], n_boot=n_boot)
        rows.append({"Outcome": name, "Method": SIMPLE, "AUROC": round(roc_auc_score(y, simple), 3),
                     "Compared with": ASA, "Difference (95% range)": f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})",
                     "Verdict": verdict(lo, hi, "The simple score", "ASA")})
        methods = {R["best"]: R["risks"][R["best"]]}
        if BEDSIDE in R["risks"]:
            methods[BEDSIDE] = R["risks"][BEDSIDE]
        if name == OUT_DEATH:
            for model_name, risk in R.get("borrowed", {}).items():
                methods[f"{model_name}, trained on death or long stay (Step 4b)"] = risk
        for label, risk in methods.items():
            d, lo, hi = compare_auroc(y, risk, simple, n_boot=n_boot)
            rows.append({"Outcome": name, "Method": label, "AUROC": round(roc_auc_score(y, risk), 3),
                         "Compared with": "Simple score", "Difference (95% range)": f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})",
                         "Verdict": verdict(lo, hi, "This method", "the simple score")})
    return pd.DataFrame(rows)


def feature_importance(ds, res, outcome=OUT_DEATH, n_repeats=3):
    """Step 8: how much the AUROC drops when each feature is shuffled in held-out patients.

    The SVM is far too slow to shuffle-test, so if it won, the next-best model is used. Returns (table, model name).
    """
    R = res[outcome]
    model_name = R["best"]
    if model_name == "SVM":
        model_name = max([m for m in R["fitted"] if m != "SVM"], key=lambda k: roc_auc_score(R["y"], R["risks"][k]))
    X = ds.X_end.loc[R["mask"]]
    per_fold = []
    for model, te in R["fitted"][model_name]:
        r = permutation_importance(model, X.iloc[te], R["y"][te], scoring="roc_auc",
                                   n_repeats=n_repeats, random_state=SEED, n_jobs=-1)
        per_fold.append(r.importances_mean)
    per_fold = pd.DataFrame(per_fold, columns=X.columns)
    table = (pd.DataFrame({"mean_auroc_drop": per_fold.mean(), "sd_across_folds": per_fold.std()})
               .sort_values("mean_auroc_drop", ascending=False))
    return table, model_name


def subgroups(ds):
    age = pd.to_numeric(ds.data["age"], errors="coerce")
    emop = pd.to_numeric(ds.data["emop"], errors="coerce")
    return {
        "Sex": ds.data["sex"].map({"M": "Male", "F": "Female"}).fillna("Unknown").to_numpy(),
        "Age": np.select([age >= 65, age < 65], ["65 and older", "Under 65"], "Unknown"),
        "Surgery": np.select([emop == 1, emop == 0], ["Emergency", "Planned"], "Unknown"),
        "Department": ds.data["department"].fillna("Unknown").astype(str).to_numpy(),
    }


def fairness_table(ds, res, min_events=5, n_boot=500):
    """Step 9: AUROC with a 95% CI for each subgroup (groups with fewer than 5 events or non-events aren't scored)."""
    rows = []
    for name, R in res.items():
        yv, s = R["y"], R["risks"][R["best"]]
        for group_name, labels_all in subgroups(ds).items():
            labels = labels_all[R["mask"]]
            for level in sorted(set(labels)):
                m = labels == level
                row = {"Outcome": name, "Group": group_name, "Subgroup": level, "Cases": int(m.sum()),
                       "Events": int(yv[m].sum()), "AUROC": np.nan, "CI low": np.nan, "CI high": np.nan}
                if yv[m].sum() >= min_events and (m.sum() - yv[m].sum()) >= min_events:
                    row["AUROC"] = roc_auc_score(yv[m], s[m])
                    row["CI low"], row["CI high"] = ci95(roc_auc_score, yv[m], s[m], n_boot=n_boot)
                rows.append(row)
    return pd.DataFrame(rows)


def new_department_test(ds, res, min_events=5):
    """Step 9: train on every department but one, test on the one the model has never seen."""
    dept_all = subgroups(ds)["Department"]
    rows = []
    for name, R in res.items():
        Xm, yv = ds.X_end.loc[R["mask"]], R["y"]
        dept = dept_all[R["mask"]]
        for d in sorted(set(dept)):
            te = dept == d
            row = {"Outcome": name, "Department never seen in training": d,
                   "Cases": int(te.sum()), "Events": int(yv[te].sum())}
            if yv[te].sum() >= min_events and yv[~te].sum() >= min_events and (te.sum() - yv[te].sum()) >= min_events:
                model = make_pipeline(Xm, "Gradient boosting").fit(Xm[~te], yv[~te])
                row["AI AUROC (department never seen)"] = round(roc_auc_score(yv[te], model.predict_proba(Xm[te])[:, 1]), 3)
                if "Gradient boosting" in R["risks"]:
                    row["AI AUROC (normal test)"] = round(roc_auc_score(yv[te], R["risks"]["Gradient boosting"][te]), 3)
                row["ASA AUROC"] = round(roc_auc_score(yv[te], R["risks"][ASA][te]), 3)
            rows.append(row)
    return pd.DataFrame(rows)


def _fmt(v):
    if isinstance(v, str):
        return v
    return "missing" if pd.isna(v) else f"{v:,.4g}"


def risk_report(caseid, ds, res, B, points, importance, n_factors=6):
    """Step 10: a plain-text risk report for one surgery, from a model that never saw that patient."""
    R = res[OUT_DEATH]
    y, risk = R["y"], R["risks"][R["best"]]
    data = ds.data.loc[R["mask"]].reset_index(drop=True)
    X = ds.X_end.loc[R["mask"]].reset_index(drop=True)
    Bm = B.loc[R["mask"]].reset_index(drop=True)
    i = int(np.flatnonzero(data["caseid"].to_numpy() == caseid)[0])
    cut_elevated, cut_high = np.quantile(risk, [0.80, 0.95])
    tier = risk_level(risk[i], cut_elevated, cut_high, y.mean()).upper()
    ticked = [item for item in points.index if points[item] > 0 and Bm[item].iloc[i] == 1]
    n_pts = int(Bm.iloc[i].to_numpy() @ points.to_numpy())
    survivors = X[y == 0]
    lines = [f"Case {caseid}: {data['opname'].iloc[i]} ({data['department'].iloc[i]}), "
             f"{data['sex'].iloc[i]}, age {_fmt(data['age'].iloc[i])}, ASA {_fmt(data['asa'].iloc[i])}",
             f"  AI risk of in-hospital death: {risk[i]:.1%}  ({risk[i] / y.mean():.1f}x the average patient)  ->  {tier}",
             f"  Bedside score: {n_pts} point{'' if n_pts == 1 else 's'}" + (f"  ({', '.join(ticked)})" if ticked else ""),
             "  Top factors the AI uses, this patient vs. a typical survivor:"]
    for f in importance.index[:n_factors]:
        col = survivors[f]
        typical = col.median() if is_numeric_dtype(col) else col.mode().iloc[0]
        lines.append(f"    {nice(f):<40} {_fmt(X[f].iloc[i]):>12}   typical: {_fmt(typical)}")
    lines.append(f"  Actual outcome: {'died in hospital' if y[i] else 'survived'}")
    return "\n".join(lines)
