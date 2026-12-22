"""The bedside score: an 11-item points checklist built from facts every hospital records before surgery.

Points come from a logistic regression on the more common outcome (death or long stay), so they are
stable; one point is about 1.65 times higher odds. A missing lab value counts as normal.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
POINT_SIZE = 0.5                       # 1 point = 0.5 on the log-odds scale (about 1.65x the odds)
SCORE_BINS = [-0.5, 0.5, 2.5, 4.5, np.inf]
SCORE_LABELS = ["0", "1-2", "3-4", "5+"]
ITEM_NAMES = [
    "Age 65-74", "Age 75 or older", "ASA 3", "ASA 4 or higher", "Emergency surgery",
    "Open surgery (not keyhole)", "Low albumin (<3.5 g/dL)", "Anemia (hemoglobin <10 g/dL)",
    "Kidney problem (creatinine >=1.5 mg/dL)", "Low sodium (<135 mmol/L)", "Low platelets (<150 x1000/uL)",
]
NESTED_BANDS = [("Age 65-74", "Age 75 or older"), ("ASA 3", "ASA 4 or higher")]   # (lower band, higher band)


def checklist(data):
    """0/1 table, one column per checklist item, for every surgery in `data`."""
    def num(col):
        return pd.to_numeric(data[col], errors="coerce")
    age, asa = num("age"), num("asa")
    items = [
        (age >= 65) & (age < 75), age >= 75, asa == 3, asa >= 4, num("emop") == 1,
        data["approach"].astype(str).str.strip().str.lower().eq("open"),
        num("preop_alb") < 3.5, num("preop_hb") < 10, num("preop_cr") >= 1.5,
        num("preop_na") < 135, num("preop_plt") < 150,
    ]
    return pd.DataFrame({name: flag.fillna(False).astype(int).to_numpy()
                         for name, flag in zip(ITEM_NAMES, items)}, index=data.index)


def items_from_inputs(age, asa, emergency, approach, alb=None, hb=None, cr=None, na=None, plt=None):
    """The same checklist for one patient typed into the app (lab values may be None)."""
    def known(v):
        return v is not None and not pd.isna(v)
    flags = [
        known(age) and 65 <= age < 75, known(age) and age >= 75, asa == 3, known(asa) and asa >= 4,
        bool(emergency), str(approach).strip().lower() == "open",
        known(alb) and alb < 3.5, known(hb) and hb < 10, known(cr) and cr >= 1.5,
        known(na) and na < 135, known(plt) and plt < 150,
    ]
    return dict(zip(ITEM_NAMES, [bool(f) for f in flags]))


def derive_points(B, y_combo, rows=None, point_size=POINT_SIZE):
    """Points per item, learned from the rows given (all rows by default) where the outcome is known.

    Age and ASA are learned as steps ("65 or older", then "75 or older" adds more), so the higher band
    always gets at least as many points as the lower one. Learned separately, older patients could get
    fewer points, because they usually tick other items (such as ASA) that already carry the risk.
    """
    rows = np.arange(len(B)) if rows is None else np.asarray(rows)
    known = rows[~np.isnan(y_combo[rows])]
    steps = B.copy()
    for lower, higher in NESTED_BANDS:
        steps[lower] = B[lower] | B[higher]                  # "this band or worse"
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(steps.iloc[known], y_combo[known].astype(int))
    step_points = pd.Series(np.clip(np.round(lr.coef_[0] / point_size), 0, None).astype(int), index=B.columns)
    points = step_points.copy()
    for lower, higher in NESTED_BANDS:
        points[higher] = step_points[lower] + step_points[higher]
    return points


def cross_validated_probs(B, outcomes, combo_key, groups, stratify_on, n_splits=5, seed=SEED):
    """Honest test: build the checklist on 4/5 of patients, score the other 1/5, repeat.

    Returns {outcome: risk per row} (NaN where the outcome is unknown is fine; callers mask it).
    """
    probs = {name: np.full(len(B), np.nan) for name in outcomes}
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(B, stratify_on, groups):
        pts = derive_points(B, outcomes[combo_key], tr).to_numpy()
        for name, y_all in outcomes.items():
            k = tr[~np.isnan(y_all[tr])]
            to_prob = LogisticRegression(max_iter=1000).fit((B.iloc[k].to_numpy() @ pts).reshape(-1, 1),
                                                            y_all[k].astype(int))
            probs[name][te] = to_prob.predict_proba((B.iloc[te].to_numpy() @ pts).reshape(-1, 1))[:, 1]
    return probs


def score_group_label(total):
    return "0" if total == 0 else "1-2" if total <= 2 else "3-4" if total <= 4 else "5+"


def score_table(B, points, death, combo):
    """Patients, deaths and outcome rates for each bedside-score group."""
    total = B.to_numpy() @ points.to_numpy()
    group = pd.cut(total, SCORE_BINS, labels=SCORE_LABELS)
    return (pd.DataFrame({"Score": group, "death": death, "combo": combo})
              .groupby("Score", observed=True)
              .agg(Patients=("death", "size"), Deaths=("death", "sum"), death_rate=("death", "mean"),
                   combo_rate=("combo", "mean")))
