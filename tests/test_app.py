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


def run_examples(at):
    at.run()
    assert not at.exception, at.exception
    at.button[0].click().run()                                    # the default patient, labs blank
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
    warnings = [c.value for c in at.caption if c.value.startswith("⚠️")]
    return first, second, bedside, warnings


def to_float(pct):
    return float(pct.rstrip("%"))


def test_app_with_saved_model(tmp_path, monkeypatch):
    df_cases, df_labs, _ = make_fake_tables(N=1500)
    model = tmp_path / "surgery_risk_model.joblib"
    bundle = build_bundle_from_tables(df_cases, df_labs, log=None)
    save_bundle(bundle, model)
    monkeypatch.setenv("SURGERY_RISK_MODEL", str(model))
    st.cache_resource.clear()

    first, second, bedside, warnings = run_examples(AppTest.from_file(APP, default_timeout=120))
    assert len(first) == 2 and all(0 <= to_float(v) <= 100 for v in first.values())
    for label in first:                                           # the sicker patient gets a higher risk
        assert to_float(second[label]) > to_float(first[label])
    assert bedside.startswith("Bedside score:") and not bedside.startswith("Bedside score: 0 ")
    weak = [n for n, t in bundle["test_results"].items() if "clearly better" not in t["verdict"]]
    assert len(warnings) == len(weak)                             # a warning under each estimate that didn't beat ASA


def test_app_builds_model_when_missing(tmp_path, monkeypatch):
    data_dir = write_fake_tables(tmp_path / "data", N=1500)
    model = tmp_path / "missing" / "surgery_risk_model.joblib"
    model.parent.mkdir()
    monkeypatch.setenv("SURGERY_RISK_MODEL", str(model))
    monkeypatch.setenv("VITALDB_DATA_DIR", str(data_dir))
    st.cache_resource.clear()

    first, _, _, _ = run_examples(AppTest.from_file(APP, default_timeout=300))
    assert len(first) == 2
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
