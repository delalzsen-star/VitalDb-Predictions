"""The exploration plots run on FAKE data (drug infusions use a stand-in for vitaldb.load_case)."""
import sys
import types

import matplotlib.pyplot as plt

from synthetic import fake_load_case_factory, make_fake_tables
from vitaldb_risk import explore


def test_exploration_plots(monkeypatch):
    fake = types.ModuleType("vitaldb")
    fake.load_case = fake_load_case_factory()
    monkeypatch.setitem(sys.modules, "vitaldb", fake)
    df_cases, df_labs, df_trks = make_fake_tables(N=300)

    case = explore.build_case_timeline(1, df_cases, df_labs, df_trks)
    assert {"meta", "timestamps_sec", "preop", "intraop_summary", "postop"} <= set(case["static"])
    assert set(case["labs"]["phase"]) <= {"Preoperative", "Intraoperative", "Postoperative"}

    figures = [explore.plot_case_timecourse(case, or_window_only=True),
               explore.plot_case_timecourse(case, or_window_only=False),
               explore.plot_lab_trends(case, min_points=2),
               explore.plot_cohort_lab_timeseries(df_labs, lab_names=["hb", "cr", "lac"], max_trajectories=100),
               explore.plot_cohort_lab_pairplot(df_labs, lab_names=["hb", "cr", "lac"])]
    assert all(f is not None for f in figures)
    plt.close("all")

    assert explore.detect_scale([1, 10, 1000]) == "log"
    assert explore.detect_scale([-1, 1, 1000]) == "symlog"
    assert explore.detect_scale([1, 2, 3]) == "linear"
