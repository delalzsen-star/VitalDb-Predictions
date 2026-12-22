"""Surgical risk estimator (student research demo). Run with:  streamlit run app.py"""
import os
from pathlib import Path

import streamlit as st

from vitaldb_risk.app_model import MODEL_FILE, build_bundle_from_tables, load_bundle, predict_risks, save_bundle
from vitaldb_risk.bedside import items_from_inputs, score_group_label
from vitaldb_risk.data import load_tables
from vitaldb_risk.features import OUT_COMBO, OUT_DEATH
from vitaldb_risk.stats import risk_level

HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("SURGERY_RISK_MODEL", HERE / MODEL_FILE))
DATA_DIR = Path(os.environ.get("VITALDB_DATA_DIR", HERE / "data"))

st.set_page_config(page_title="Surgical risk estimator", layout="centered")


@st.cache_resource(show_spinner=False)
def get_bundle():
    """The saved model; if it is missing or from another scikit-learn version, rebuild it from VitalDB (once)."""
    bundle = load_bundle(MODEL_PATH)
    if bundle is not None:
        return bundle
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        cache = DATA_DIR if os.access(DATA_DIR, os.W_OK) else None
    except OSError:
        cache = None                                      # folder not writable: download without keeping a copy
    with st.spinner("First start: downloading VitalDB and training the model (about 1-3 minutes)..."):
        tables = load_tables(cache, names=("cases", "labs"))
        bundle = build_bundle_from_tables(tables["cases"], tables["labs"], log=None)
    try:
        save_bundle(bundle, MODEL_PATH)
    except OSError:
        pass
    return bundle


try:
    bundle = get_bundle()
except Exception as err:                                  # e.g. VitalDB can't be reached from this server
    st.error("The model isn't available: there is no saved `surgery_risk_model.joblib` that this server can "
             f"open, and building one from VitalDB failed ({type(err).__name__}). Run Step 11 of "
             "`notebooks/02_risk_model.ipynb` and upload `surgery_risk_model.joblib` and `requirements.txt` "
             "to the repository.")
    st.stop()


RATE_KEY = {OUT_DEATH: "death_rate", OUT_COMBO: "combo_rate"}
weak_outcomes = {name for name, t in bundle["test_results"].items()
                 if "clearly better" not in t["verdict"] and name in RATE_KEY}


def options(col):
    return [v for v in bundle["categories"][col] if v not in ("missing", "nan")]


st.title("Surgical risk estimator")
st.caption("Estimates an adult patient's risk using information known by the end of surgery.")
st.warning(
    "**Student research project, not medical advice.** This model was built from past surgeries at one "
    "hospital in South Korea and has not been tested on other patients. Don't use it to make care "
    "decisions, and don't type in names or anything else that could identify a real person.")

with st.form("patient"):
    st.subheader("Before surgery")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", min_value=18, max_value=100, value=60)
    sex = c2.selectbox("Sex", ["F", "M"], format_func=lambda s: {"F": "Female", "M": "Male"}[s])
    height = c1.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=165.0)
    weight = c2.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=65.0)
    asa = c1.selectbox("ASA physical status", [1, 2, 3, 4, 5], index=1,
                       help="1 healthy, 2 mild disease, 3 severe disease, 4 severe disease that is a constant "
                            "threat to life, 5 not expected to survive without the operation")
    department = c2.selectbox("Surgical department", options("department"))
    approach = c1.selectbox("Surgical approach", options("approach"))
    emergency = c2.checkbox("Emergency surgery")

    st.markdown("**Pre-op lab results** (leave blank if unknown)")
    c3, c4 = st.columns(2)
    alb = c3.number_input("Albumin (g/dL)", min_value=0.5, max_value=7.0, value=None, step=0.1)
    hb = c4.number_input("Hemoglobin (g/dL)", min_value=2.0, max_value=25.0, value=None, step=0.1)
    cr = c3.number_input("Creatinine (mg/dL)", min_value=0.1, max_value=20.0, value=None, step=0.1)
    na = c4.number_input("Sodium (mmol/L)", min_value=100.0, max_value=180.0, value=None, step=1.0)
    plt_count = c3.number_input("Platelets (x1000 per µL)", min_value=1.0, max_value=1500.0, value=None, step=1.0)

    st.subheader("During surgery")
    c5, c6 = st.columns(2)
    surgery_min = c5.number_input("Surgery length (minutes)", min_value=5, max_value=1500, value=120)
    ebl = c6.number_input("Blood loss (mL)", min_value=0, max_value=20000, value=100)
    transfusion = c5.checkbox("Blood or plasma transfusion given")

    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    inputs = {"age": age, "sex": sex, "bmi": weight / (height / 100) ** 2, "asa": asa, "emop": int(emergency),
              "department": department, "approach": approach, "preop_alb": alb, "preop_hb": hb,
              "preop_cr": cr, "preop_na": na, "preop_plt": plt_count, "surgery_min": surgery_min,
              "intraop_ebl": ebl, "any_transfusion": int(transfusion)}
    risks = predict_risks(bundle, inputs)

    # Bedside score: the points checklist
    items = items_from_inputs(age, asa, emergency, approach, alb=alb, hb=hb, cr=cr, na=na, plt=plt_count)
    ticked = {k: bundle["points"].get(k, 0) for k, on in items.items() if on and bundle["points"].get(k, 0) > 0}
    total = sum(ticked.values())
    score_label = score_group_label(total)
    group = bundle["score_table"].get(score_label)

    st.subheader("Estimated risk")
    for box, name in zip(st.columns(len(risks)), risks):
        base = bundle["base_rate"][name]
        use_bedside = name in weak_outcomes and group is not None
        if use_bedside:              # the AI model didn't beat ASA here, so show what really happened instead
            p = group[RATE_KEY[name]]
            tier = risk_level(p, base, 2 * base, base)
        else:
            p = risks[name]
            tier = risk_level(p, *bundle["risk_cutoffs"][name], base)
        box.metric(bundle["labels"][name], f"{p:.1%}")
        box.caption(f"{tier} risk: {p / base:.1f}x the average patient ({base:.1%})")
        if use_bedside:
            box.caption(f"From the bedside score: the share of the {group['patients']:,} past patients with a "
                        f"score of {score_label} who had this outcome.")
        elif name in weak_outcomes:
            box.caption("⚠️ In testing, this estimate was no better than the ASA score alone, so treat it as rough.")
        else:
            box.caption("From the AI model.")

    st.subheader(f"Bedside score: {total} point{'' if total == 1 else 's'}")
    st.write(", ".join(f"{k} (+{v})" for k, v in ticked.items()) if ticked else "No checklist items apply.")
    if group:
        st.caption(f"In the data, {group['death_rate']:.1%} of the {group['patients']:,} patients with a score of "
                   f"{score_label} died in the hospital, and {group['combo_rate']:.1%} died or stayed "
                   f"{bundle['long_stay_days']}+ days.")

with st.expander("About this model"):
    st.markdown(f"- Trained on **{bundle['n_cases']:,} surgeries** from the public VitalDB dataset "
                "(Seoul National University Hospital).")
    for name, t in bundle["test_results"].items():
        st.markdown(f"- **{bundle['labels'][name]}:** the AI model scored AUROC {t['auroc']:.2f} when tested on "
                    f"patients it never saw, vs. {t['asa_auroc']:.2f} for the ASA score alone. {t['verdict']}."
                    + (" So for this outcome the app shows the real rate among past patients with the same "
                       "bedside score instead." if name in weak_outcomes else ""))
    st.markdown("- AUROC is the chance the model gives a higher risk to a patient who had the outcome than to "
                "one who didn't (0.5 = coin flip, 1.0 = perfect).")
    st.markdown("- **High** risk means among the riskiest 5% of patients in the data and at least twice the "
                "average risk; **Elevated** means among the riskiest 20% and above the average. For estimates "
                "from the bedside score, High means at least twice the average and Elevated above the average.")
    st.markdown("- This app uses a simpler 15-input version of the project's model, so its scores differ "
                "slightly from the full model's. Blank lab values are allowed. Adults only.")
