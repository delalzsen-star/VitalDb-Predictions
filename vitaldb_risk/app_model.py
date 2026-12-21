"""The small 15-input model behind the web app: build, test, save, load and predict."""
import numpy as np
import pandas as pd
import sklearn
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import roc_auc_score

from .bedside import checklist, derive_points, score_table
from .features import OUT_COMBO, OUT_DEATH, build_dataset, make_X
from .models import cv_risk, make_pipeline
from .stats import compare_auroc, verdict

MODEL_FILE = "surgery_risk_model.joblib"
APP_FEATURES = ["age", "sex", "bmi", "asa", "emop", "department", "approach",
                "preop_alb", "preop_hb", "preop_cr", "preop_na", "preop_plt",
                "surgery_min", "intraop_ebl", "any_transfusion"]


def build_app_bundle(ds, points, by_score, asa_risks=None, log=print):
    """Train and honestly test the app model for both outcomes; return everything the app needs."""
    X_app = make_X(ds.data, APP_FEATURES)
    bundle = {
        "features": APP_FEATURES,
        "categories": {c: sorted(X_app[c].unique()) for c in X_app.columns if not is_numeric_dtype(X_app[c])},
        "points": {item: int(p) for item, p in points.items()},
        "score_table": {str(g): {"patients": int(r["Patients"]), "death_rate": float(r["death_rate"]),
                                 "combo_rate": float(r["combo_rate"])} for g, r in by_score.iterrows()},
        "labels": {OUT_DEATH: "Death in the hospital",
                   OUT_COMBO: f"Death or a hospital stay of {ds.long_stay_days:.0f}+ days"},
        "long_stay_days": int(round(ds.long_stay_days)),
        "n_cases": len(ds.data),
        "sklearn_version": sklearn.__version__,
        "models": {}, "base_rate": {}, "risk_cutoffs": {}, "test_results": {},
    }
    for name, y_all in ds.outcomes.items():
        m = ~np.isnan(y_all)
        yv, gv, Xm = y_all[m].astype(int), ds.groups[m], X_app.loc[m]
        # 1) Honest test first: every patient is scored by a model that never saw them
        risk_app, _ = cv_risk(Xm, yv, gv, "Gradient boosting")
        if asa_risks is not None:
            asa_cv = asa_risks[name]
        else:
            asa_cv, _ = cv_risk(ds.X_asa.loc[m], yv, gv, "Logistic regression")
        d, lo, hi = compare_auroc(yv, risk_app, asa_cv)
        bundle["test_results"][name] = {"auroc": round(roc_auc_score(yv, risk_app), 3),
                                        "asa_auroc": round(roc_auc_score(yv, asa_cv), 3),
                                        "verdict": verdict(lo, hi, "The app model", "ASA")}
        bundle["base_rate"][name] = float(yv.mean())
        bundle["risk_cutoffs"][name] = [float(q) for q in np.quantile(risk_app, [0.80, 0.95])]
        # 2) The model the app uses, trained on all patients
        bundle["models"][name] = make_pipeline(Xm, "Gradient boosting").fit(Xm, yv)
        t = bundle["test_results"][name]
        if log:
            log(f"{name}: app model AUROC {t['auroc']} vs ASA {t['asa_auroc']} -> {t['verdict']}")
    return bundle


def build_bundle_from_tables(df_cases, df_labs, log=print):
    """Everything from the raw VitalDB tables (used by the app when no saved model is available)."""
    ds = build_dataset(df_cases, df_labs)
    B = checklist(ds.data)
    points = derive_points(B, ds.outcomes[OUT_COMBO])
    by_score = score_table(B, points, ds.outcomes[OUT_DEATH], ds.outcomes[OUT_COMBO])
    return build_app_bundle(ds, points, by_score, log=log)


def save_bundle(bundle, path=MODEL_FILE):
    import joblib
    joblib.dump(bundle, path)


def load_bundle(path=MODEL_FILE):
    """Load a saved bundle; returns None if it is missing, unreadable, or from another scikit-learn version."""
    import warnings
    import joblib
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bundle = joblib.load(path)
    except Exception:
        return None
    if bundle.get("sklearn_version") != sklearn.__version__:
        return None
    return bundle


def predict_risks(bundle, inputs):
    """Risk for each outcome from a dict of the 15 app inputs (blank labs = None)."""
    X = pd.DataFrame([inputs])[bundle["features"]]
    for col in X.columns:
        if col in bundle["categories"]:
            X[col] = X[col].astype(str)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)   # blank -> missing
    return {name: float(model.predict_proba(X)[0, 1]) for name, model in bundle["models"].items()}
