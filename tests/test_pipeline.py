"""End-to-end checks on FAKE data (no internet needed). Run with:  pytest -q"""
import numpy as np
import pandas as pd
import pytest

from synthetic import fake_load_case_factory, make_fake_tables, write_fake_tables
from vitaldb_risk.bedside import ITEM_NAMES, NESTED_BANDS, checklist, derive_points, items_from_inputs
from vitaldb_risk.blood_pressure import blood_pressure_test, download_bp
from vitaldb_risk.features import NEVER_USE, OUT_COMBO, OUT_DEATH, build_dataset, version1_table


@pytest.fixture(scope="module")
def tables():
    return make_fake_tables(N=2000, seed=0)


@pytest.fixture(scope="module")
def ds(tables):
    df_cases, df_labs, _ = tables
    return build_dataset(df_cases, df_labs)


def test_no_leaky_inputs(ds):
    assert not NEVER_USE & set(ds.X_end.columns)
    assert not NEVER_USE & set(ds.X_pre.columns)
    assert set(ds.X_pre.columns) <= set(ds.X_end.columns)
    # Labs drawn after the case ended must never be inputs
    assert not any(c.startswith("lab_post") for c in ds.X_end.columns)


def test_outcomes(ds):
    death, combo = ds.outcomes[OUT_DEATH], ds.outcomes[OUT_COMBO]
    assert set(np.unique(death)) <= {0.0, 1.0}
    assert np.all(combo[death == 1] == 1)                 # every death counts in the combined outcome
    assert np.nanmean(combo) > np.nanmean(death)


def test_version1_table_is_leaky_and_aligned(tables, ds):
    df_cases, df_labs, _ = tables
    X, y, caseids = version1_table(df_cases, df_labs)
    assert "icu_days" in X.columns                        # the leak the project found
    assert (caseids == ds.data["caseid"].to_numpy()).all()


def test_checklist_matches_app_inputs(ds):
    B = checklist(ds.data)
    assert list(B.columns) == ITEM_NAMES
    i = 0
    r = ds.data.iloc[i]
    from_app = items_from_inputs(r["age"], r["asa"], r["emop"] == 1, r["approach"], alb=r["preop_alb"],
                                 hb=r["preop_hb"], cr=r["preop_cr"], na=r["preop_na"], plt=r["preop_plt"])
    assert [int(v) for v in from_app.values()] == B.iloc[i].tolist()


def test_higher_bands_never_get_fewer_points(ds):
    B = checklist(ds.data)
    # Make the older band look protective, as can happen when older patients also tick other items
    y = ds.outcomes[OUT_COMBO].copy()
    old = (B["Age 75 or older"] == 1).to_numpy()
    y[old & ~np.isnan(y)] = 0
    points = derive_points(B, y)
    for lower, higher in NESTED_BANDS:
        assert points[higher] >= points[lower] >= 0


def test_blood_pressure_step(tables, ds, tmp_path):
    _, _, df_trks = tables
    bp = download_bp(ds.data["caseid"], df_trks, cache=str(tmp_path / "bp.csv"), max_cases=1000,
                     workers=4, log=lambda *_: None, load_case=fake_load_case_factory())
    assert len(bp) > 900 and set(bp["bp_source"]) <= {"arterial line", "cuff", "none"}
    table = blood_pressure_test(ds, bp, min_events=5, log=lambda *_: None)
    assert OUT_COMBO in set(table["Outcome"])


def test_train_script_quick(tmp_path):
    import train

    data_dir = write_fake_tables(tmp_path / "data", N=2000)
    out = tmp_path / "results"
    model = tmp_path / "app" / "surgery_risk_model.joblib"
    model.parent.mkdir()
    train.main(["--data-dir", str(data_dir), "--out", str(out), "--quick", "--app-model-path", str(model)])

    for name in ["model_results", "ai_vs_asa_verdict", "bedside_score_card", "leakage_check",
                 "train_on_combined_outcome", "feature_importance_death_or_long_stay",
                 "flagging_rules", "confusion_matrix_metrics", "feature_importance", "fairness_by_subgroup",
                 "new_department_test", "calibration_by_risk_group"]:
        assert (out / f"{name}.csv").exists(), name
    for name in ["bedside_score", "roc_and_decision_curves", "calibration_by_risk_group", "confusion_matrices",
                 "feature_importance", "feature_importance_death_or_long_stay", "fairness_by_subgroup"]:
        assert (out / "figures" / f"{name}.png").exists(), name
    assert model.exists() and (model.parent / "requirements.txt").exists()

    leaks = pd.read_csv(out / "leakage_check.csv")
    assert leaks["AUROC"].iloc[0] > leaks["AUROC"].iloc[-1]   # the leaky version looks (falsely) better

    borrowed = pd.read_csv(out / "train_on_combined_outcome.csv")
    assert list(borrowed["Model"]) == ["Gradient boosting, trained on death or long stay"]
    assert borrowed["AUROC"].between(0, 1).all()

    simple = pd.read_csv(out / "simple_score_comparison.csv")
    assert simple["Method"].str.startswith("Simple score").sum() == 2          # one per outcome, vs ASA
    assert (simple["Compared with"] == "Simple score").sum() >= 4             # best AI and bedside, both outcomes
    assert simple["Method"].str.contains("Step 4b").any()                     # the borrowed model, for death
    assert simple["AUROC"].between(0, 1).all()


def test_risk_level_never_calls_a_below_average_patient_high():
    from vitaldb_risk.stats import risk_level
    # Rare outcome: the 80th and 95th percentiles sit below the average risk (as for death in the real run)
    assert risk_level(0.002, cut_elevated=0.0009, cut_high=0.0055, average=0.0089) == "Low"
    assert risk_level(0.010, cut_elevated=0.0009, cut_high=0.0055, average=0.0089) == "Elevated"
    assert risk_level(0.020, cut_elevated=0.0009, cut_high=0.0055, average=0.0089) == "High"
    # Common outcome: the percentiles decide
    assert risk_level(0.12, cut_elevated=0.14, cut_high=0.53, average=0.108) == "Low"
    assert risk_level(0.50, cut_elevated=0.14, cut_high=0.53, average=0.108) == "Elevated"
    assert risk_level(0.60, cut_elevated=0.14, cut_high=0.53, average=0.108) == "High"
