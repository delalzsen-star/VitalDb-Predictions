"""Run the whole analysis and export the web app's model.

    python train.py                      # everything (roughly 10-30 minutes)
    python train.py --quick              # logistic regression + gradient boosting only (a few minutes)
    python train.py --blood-pressure 1500    # also test low blood pressure on 1,500 cases (slow, needs internet)

Tables and figures go to results/. The app's model goes to surgery_risk_model.joblib, and requirements.txt
is updated to the exact library versions used, so the app on Streamlit loads the same model.
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402

from vitaldb_risk import evaluate, plots  # noqa: E402
from vitaldb_risk.app_model import MODEL_FILE, build_app_bundle, save_bundle  # noqa: E402
from vitaldb_risk.data import load_tables  # noqa: E402
from vitaldb_risk.features import OUT_COMBO, OUT_DEATH, build_dataset, summary_lines  # noqa: E402
from vitaldb_risk.models import AI_MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data", help="where the VitalDB tables are cached (default: data/)")
    p.add_argument("--out", default="results", help="folder for tables and figures (default: results/)")
    p.add_argument("--quick", action="store_true", help="skip the random forest and SVM (much faster)")
    p.add_argument("--skip-app", action="store_true", help="don't export the web app's model")
    p.add_argument("--app-model-path", default=str(ROOT / MODEL_FILE), help="where to save the app's model")
    p.add_argument("--blood-pressure", type=int, default=0, metavar="N",
                   help="also test low blood pressure on N random cases (0 = skip; -1 = all cases)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    plots.apply_style()
    models = ["Logistic regression", "Gradient boosting"] if args.quick else AI_MODELS
    t_start = time.time()

    def save_table(df, name, index=False):
        df.to_csv(out / f"{name}.csv", index=index)

    def save_fig(fig, name):
        fig.savefig(out / "figures" / f"{name}.png")
        plt.close(fig)

    def step(title):
        print(f"\n=== {title} ({time.time() - t_start:.0f} s) ===", flush=True)

    step("Loading VitalDB")
    tables = load_tables(args.data_dir)
    df_cases, df_labs, df_trks = tables["cases"], tables["labs"], tables["trks"]
    ds = build_dataset(df_cases, df_labs)
    print("\n".join(summary_lines(ds)))

    step(f"Step 3: AI vs. ASA ({', '.join(models)})")
    res, results, verdicts = evaluate.compare_with_asa(ds, models)
    save_table(results, "model_results")
    save_table(verdicts, "ai_vs_asa_verdict")
    print(verdicts.to_string(index=False))

    step("Step 4: bedside score")
    B, points, card, bed_test, by_score = evaluate.bedside_evaluation(ds, res)
    save_table(card, "bedside_score_card", index=True)
    save_table(bed_test, "bedside_score_vs_asa")
    save_table(by_score.round(4), "bedside_score_groups", index=True)
    save_fig(plots.bedside_score_chart(by_score), "bedside_score")
    print(card.to_string())

    step("Step 4b: train on death or long stay, judge on death")
    borrowed = evaluate.borrow_strength(ds, res, [m for m in ("Random forest", "Gradient boosting") if m in models])
    save_table(borrowed, "train_on_combined_outcome")
    print(borrowed.to_string(index=False))

    step("Step 4c: a fairer comparator (ASA + age + emergency)")
    simple = evaluate.simple_score_comparison(ds, res)
    save_table(simple, "simple_score_comparison")
    print(simple.to_string(index=False))

    step("Step 5: leak check (Version 1 vs. Version 2)")
    leaks = evaluate.leakage_check(df_cases, df_labs, ds, res)
    save_table(leaks, "leakage_check")
    print(leaks.to_string(index=False))

    step("Step 6: ROC and decision curves")
    save_fig(plots.roc_and_decision_curves(res), "roc_and_decision_curves")

    step("Step 7: calibration, flagging rules and confusion matrices")
    R = res[OUT_DEATH]
    cal = evaluate.calibration_table(R["y"], R["risks"][R["best"]])
    save_table(cal, "calibration_by_risk_group")
    save_fig(plots.calibration_chart(cal, R["best"], R["y"].sum()), "calibration_by_risk_group")
    flags, flag_sets, cm_table, n_flagged = evaluate.flagging_rules(ds, res, models)
    save_table(flags, "flagging_rules")
    save_table(cm_table.round(4), "confusion_matrix_metrics")
    save_fig(plots.confusion_matrices(R["y"], flag_sets, n_flagged), "confusion_matrices")
    print(flags.to_string(index=False))

    step("Step 8: permutation importance")
    importance, imp_model = evaluate.feature_importance(ds, res, OUT_DEATH)
    save_table(importance, "feature_importance", index=True)
    save_fig(plots.importance_chart(importance, imp_model, OUT_DEATH), "feature_importance")
    importance_combo, imp_model_combo = evaluate.feature_importance(ds, res, OUT_COMBO)
    save_table(importance_combo, "feature_importance_death_or_long_stay", index=True)
    save_fig(plots.importance_chart(importance_combo, imp_model_combo, OUT_COMBO),
             "feature_importance_death_or_long_stay")

    step("Step 9: fairness and the new-department test")
    fairness = evaluate.fairness_table(ds, res)
    save_table(fairness.round(4), "fairness_by_subgroup")
    save_fig(plots.fairness_chart(fairness, res), "fairness_by_subgroup")
    save_table(evaluate.new_department_test(ds, res), "new_department_test")

    step("Step 10: example risk reports")
    risk = R["risks"][R["best"]]
    caseids = ds.data.loc[R["mask"], "caseid"].to_numpy()
    reports = [evaluate.risk_report(int(caseids[i]), ds, res, B, points, importance)
               for i in (int(np.argmax(risk)), int(np.argsort(risk)[len(risk) // 2]))]
    (out / "example_risk_reports.txt").write_text("\n\n".join(reports) + "\n", encoding="utf-8")
    print(reports[0])

    if args.blood_pressure:
        from vitaldb_risk.blood_pressure import blood_pressure_test, download_bp
        step("Step 15: low blood pressure during surgery")
        max_cases = None if args.blood_pressure < 0 else args.blood_pressure
        bp = download_bp(ds.data["caseid"], df_trks, cache=str(Path(args.data_dir) / "bp_features.csv"),
                         max_cases=max_cases)
        bp_table = blood_pressure_test(ds, bp)
        save_table(bp_table, "blood_pressure_test")
        print(bp_table.to_string(index=False))

    if not args.skip_app:
        step("Step 11: the web app's model")
        asa_risks = {name: res[name]["risks"][evaluate.ASA] for name in res}
        bundle = build_app_bundle(ds, points, by_score, asa_risks=asa_risks)
        save_bundle(bundle, args.app_model_path)
        req = Path(args.app_model_path).parent / "requirements.txt"
        req.write_text("streamlit\n"
                       f"scikit-learn=={sklearn.__version__}\n"
                       f"numpy=={np.__version__}\n"
                       f"pandas=={pd.__version__}\n"
                       "joblib\n", encoding="utf-8")
        print(f"Saved {args.app_model_path} and {req}")
        print(f"On Streamlit Community Cloud, choose Python {platform.python_version_tuple()[0]}."
              f"{platform.python_version_tuple()[1]} under Advanced settings.")

    step(f"Done. Results are in {out}/")


if __name__ == "__main__":
    sys.exit(main())
