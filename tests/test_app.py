"""Clicks through the Streamlit app with Streamlit's own test tool, on FAKE data. Run with:  pytest -q"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from synthetic import make_fake_tables, write_fake_tables  # noqa: E402
from vitaldb_risk.app_model import build_bundle_from_tables, save_bundle  # noqa: E402

# Streamlit looks for a short name like "app.py" next to the calling file, so always use the full path
APP = str(Path(__file__).resolve().parents[1] / "app.py")


RESEARCH = "A student, teacher, judge or researcher exploring this project"
PATIENT = "A patient, or someone in a patient's family"


def start(at, who=RESEARCH):
    at.run()
    assert not at.exception, at.exception
    assert not at.button                                          # nothing to fill in until the user says who they are
    at.radio[0].set_value(who).run()
    assert not at.exception, at.exception
    return at


NORMAL_LABS = {"Albumin (g/dL)": 4.0, "Hemoglobin (g/dL)": 13.0, "Creatinine (mg/dL)": 0.9,
               "Sodium (mmol/L)": 140.0, "Platelets (x1000 per µL)": 250.0}


def fill_labs(at, labs=NORMAL_LABS):
    inputs = {n.label: n for n in at.number_input}
    for name, value in labs.items():
        inputs[name].set_value(value)
    return at


def run_examples(at):
    start(at)
    fill_labs(at)
    at.button[0].click().run()                                    # the default patient, normal labs
    assert not at.exception, at.exception
    first = {m.label: m.value for m in at.metric}

    inputs = {n.label: n for n in at.number_input}                # a much sicker patient
    inputs["Age (years)"].set_value(80)
    inputs["Albumin (g/dL)"].set_value(2.8)
    next(s for s in at.selectbox if s.label == "ASA physical status").select(4)
    next(c for c in at.checkbox if c.label == "Emergency surgery").check()
    at.button[0].click().run()
    assert not at.exception, at.exception
    second = {m.label: m.value for m in at.metric}
    bedside = [s.value for s in at.subheader if s.value.startswith("Bedside")][0]
    sources = [c.value for c in at.caption if c.value.startswith("From the")]
    return first, second, bedside, sources


def to_float(pct):
    return float(pct.rstrip("%"))


def test_app_with_saved_model(tmp_path, monkeypatch):
    df_cases, df_labs, _ = make_fake_tables(N=1500)
    model = tmp_path / "surgery_risk_model.joblib"
    bundle = build_bundle_from_tables(df_cases, df_labs, log=None)
    save_bundle(bundle, model)
    monkeypatch.setenv("SURGERY_RISK_MODEL", str(model))
    st.cache_resource.clear()

    first, second, bedside, sources = run_examples(AppTest.from_file(APP, default_timeout=120))
    weak = [n for n, t in bundle["test_results"].items() if "clearly better" not in t["verdict"]]
    assert len(first) == 2 - len(weak) and all(0 <= to_float(v) <= 100 for v in first.values())
    for label, source in zip(first, sources):                     # the AI model gives the sicker patient a higher risk
        if source == "From the AI model.":                        # (bedside rates in fake data mean nothing)
            assert to_float(second[label]) > to_float(first[label])
    assert bedside.startswith("Bedside score:") and not bedside.startswith("Bedside score: 0 ")
    # Each personal estimate says it comes from the AI model; an outcome whose model didn't beat ASA gets none
    assert len(sources) == len(first) and all(s == "From the AI model." for s in sources)


def test_app_builds_model_when_missing(tmp_path, monkeypatch):
    data_dir = write_fake_tables(tmp_path / "data", N=1500)
    model = tmp_path / "missing" / "surgery_risk_model.joblib"
    model.parent.mkdir()
    monkeypatch.setenv("SURGERY_RISK_MODEL", str(model))
    monkeypatch.setenv("VITALDB_DATA_DIR", str(data_dir))
    st.cache_resource.clear()

    run_examples(AppTest.from_file(APP, default_timeout=300))
    assert model.exists()                                         # saved, so the next start is fast


def test_app_explains_when_no_model_can_be_made(tmp_path, monkeypatch):
    broken = tmp_path / "data"
    broken.mkdir()
    (broken / "cases.csv.gz").write_bytes(b"not a real file")    # loading the data fails
    monkeypatch.setenv("SURGERY_RISK_MODEL", str(tmp_path / "none.joblib"))
    monkeypatch.setenv("VITALDB_DATA_DIR", str(broken))
    st.cache_resource.clear()

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.error and "surgery_risk_model.joblib" in at.error[0].value
    assert not at.button                                          # the form isn't shown


def test_weak_outcome_shows_group_rates_not_a_personal_estimate(tmp_path, monkeypatch):
    """When the AI death model didn't beat ASA, no death estimate is shown next to the other estimate (which could
    contradict it); the bedside group's death and death-or-long-stay rates are shown together instead."""
    import joblib
    df_cases, df_labs, _ = make_fake_tables(N=1500)
    bundle = build_bundle_from_tables(df_cases, df_labs, log=None)
    death, combo = list(bundle["test_results"])
    bundle["test_results"][death]["verdict"] = "No clear difference (95% range includes 0)"   # force the weak case
    bundle["test_results"][combo]["verdict"] = "The app model is clearly better than ASA"
    model = tmp_path / "surgery_risk_model.joblib"
    joblib.dump(bundle, model)
    monkeypatch.setenv("SURGERY_RISK_MODEL", str(model))
    st.cache_resource.clear()

    at = fill_labs(start(AppTest.from_file(APP, default_timeout=120)))
    at.button[0].click().run()                                    # default patient, normal labs
    assert not at.exception, at.exception
    assert [m.label for m in at.metric] == [f"Death or {bundle['long_stay_days']}+ days in hospital after surgery"]
    captions = [c.value for c in at.caption]
    assert any(c.startswith("No personal estimate for death") for c in captions)
    group = [c for c in captions if c.startswith("Past patients with a score of")][0]
    assert "died in the hospital" in group and "after surgery" in group
    assert "score of 0 to 2" in group or "score of 3 to 4" in group or "score of 5+" in group


def saved_model(tmp_path, monkeypatch):
    df_cases, df_labs, _ = make_fake_tables(N=1500)
    bundle = build_bundle_from_tables(df_cases, df_labs, log=None)
    model = tmp_path / "surgery_risk_model.joblib"
    save_bundle(bundle, model)
    monkeypatch.setenv("SURGERY_RISK_MODEL", str(model))
    st.cache_resource.clear()
    return bundle


def test_patients_are_pointed_to_their_care_team(tmp_path, monkeypatch):
    saved_model(tmp_path, monkeypatch)
    at = start(AppTest.from_file(APP, default_timeout=120), who=PATIENT)
    assert not at.button and not at.number_input                  # no form for patients or their families
    assert at.info and "care team" in at.info[0].value
    assert any(e.label == "About this model" for e in at.expander)


def test_example_patients_fill_the_form(tmp_path, monkeypatch):
    from vitaldb_risk.bedside import items_from_inputs
    bundle = saved_model(tmp_path, monkeypatch)
    at = start(AppTest.from_file(APP, default_timeout=120))

    def run(example):
        next(s for s in at.selectbox if s.label == "Start from").select(example).run()
        assert not at.exception, at.exception
        at.button[0].click().run()
        assert not at.exception, at.exception
        values = {n.label: n.value for n in at.number_input}
        bedside = [s.value for s in at.subheader if s.value.startswith("Bedside")][0]
        return values, {m.label: to_float(m.value) for m in at.metric}, bedside

    low_inputs, low, _ = run("Made-up example: lower risk (planned keyhole surgery)")
    high_inputs, high, bedside = run("Made-up example: higher risk (emergency open surgery)")
    assert low_inputs["Age (years)"] == 45 and high_inputs["Age (years)"] == 78
    assert high_inputs["Albumin (g/dL)"] == 2.8                   # every lab is filled in, so no blank-lab warning
    items = items_from_inputs(78, 4, True, "Open", alb=2.8, hb=9.2, cr=1.6, na=132.0, plt=120.0)
    expected = sum(bundle["points"].get(k, 0) for k, on in items.items() if on)
    assert bedside.startswith(f"Bedside score: {expected} point")
    for name in low:                                              # the AI model ranks the sicker example higher
        assert high[name] > low[name]


def test_blank_labs_are_required_not_treated_as_normal(tmp_path, monkeypatch):
    saved_model(tmp_path, monkeypatch)
    at = start(AppTest.from_file(APP, default_timeout=120))

    def asks_for_labs():
        return any("all five lab results" in w.value for w in at.warning)

    def bedside_shown():
        return any(s.value.startswith("Bedside") for s in at.subheader)

    at.button[0].click().run()                                    # the default patient leaves the labs blank
    assert not at.exception, at.exception
    assert asks_for_labs() and not at.metric and not bedside_shown()
    fill_labs(at, dict(list(NORMAL_LABS.items())[:4]))            # four of five is still not enough
    at.button[0].click().run()
    assert asks_for_labs() and not bedside_shown()
    fill_labs(at)
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert not asks_for_labs() and bedside_shown()
