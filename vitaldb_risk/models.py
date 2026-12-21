"""The four AI models and patient-grouped cross-validation."""
import numpy as np
from pandas.api.types import is_numeric_dtype
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
AI_MODELS = ["Logistic regression", "Random forest", "SVM", "Gradient boosting"]


def _scaled_numbers():
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler())])


def make_pipeline(X, model_name, seed=SEED):
    """Preprocessing + model. Rare categories (fewer than 20 cases) are pooled together."""
    num_cols = [c for c in X.columns if is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
    if model_name == "Gradient boosting":            # handles missing values on its own
        num_step = "passthrough"
        clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                             min_samples_leaf=40, l2_regularization=1.0, random_state=seed)
    elif model_name == "Random forest":               # many decision trees that vote
        num_step = SimpleImputer(strategy="median", add_indicator=True)
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features="sqrt",
                                     n_jobs=-1, random_state=seed)
    elif model_name == "SVM":                         # RBF support vector machine; calibration turns scores into risks
        num_step = _scaled_numbers()
        clf = CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                                         cache_size=1000, random_state=seed),
                                     method="sigmoid", cv=3, ensemble=False)
    elif model_name == "Logistic regression":
        num_step = _scaled_numbers()
        clf = LogisticRegression(C=0.05, max_iter=5000)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    prep = ColumnTransformer([("num", num_step, num_cols), ("cat", onehot, cat_cols)])
    return Pipeline([("prep", prep), ("model", clf)])


def cv_risk(X, y, groups, model_name, n_splits=5, seed=SEED):
    """Every case gets a risk from a model that never saw that patient.

    Returns (risk array, [(fitted model, test indices), ...]).
    """
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    risk, fitted = np.zeros(len(y)), []
    for tr, te in cv.split(X, y, groups):
        model = make_pipeline(X, model_name, seed).fit(X.iloc[tr], y[tr])
        risk[te] = model.predict_proba(X.iloc[te])[:, 1]
        fitted.append((model, te))
    return risk, fitted
