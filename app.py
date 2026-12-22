"""Surgical risk estimator (student research demo). Run with:  streamlit run app.py"""
import os
from pathlib import Path

import streamlit as st

from vitaldb_risk.app_model import MODEL_FILE, build_bundle_from_tables, load_bundle, predict_risks, save_bundle
from vitaldb_risk.bedside import ITEM_NAMES, items_from_inputs, score_group_label
from vitaldb_risk.data import load_tables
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


# Outcomes whose AI model did not clearly beat ASA in testing get no personal estimate
weak_outcomes = [name for name, t in bundle["test_results"].items() if "clearly better" not in t["verdict"]]
LAB_ITEMS = ITEM_NAMES[6:11]          # albumin, hemoglobin, creatinine, sodium, platelets (same order as the form)


def label(name):
    """The outcome's name, saying plainly that a long stay is counted after surgery."""
    days = bundle["long_stay_days"]
    return bundle["labels"][name].replace(f"a hospital stay of {days}+ days", f"{days}+ days in hospital after surgery")


def score_group(total):
    """The bedside group for a total score. Scores 0 and 1-2 are reported together: with 7 and 10 deaths, the
    difference between them is noise, and kept apart a risk factor could appear to lower the death rate."""
    table, label = bundle["score_table"], score_group_label(total)
    if label in ("0", "1-2") and "0" in table and "1-2" in table:
        a, b = table["0"], table["1-2"]
        n = a["patients"] + b["patients"]
        return {"patients": n,
                "death_rate": (a["death_rate"] * a["patients"] + b["death_rate"] * b["patients"]) / n,
                "combo_rate": (a["combo_rate"] * a["patients"] + b["combo_rate"] * b["patients"]) / n}, "0 to 2"
    return table.get(label), label.replace("-", " to ")


def options(col):
    return [v for v in bundle["categories"][col] if v not in ("missing", "nan")]


def show_about():
    with st.expander("About this model"):
        st.markdown(f"- Trained on **{bundle['n_cases']:,} surgeries** from the public VitalDB dataset "
                    "(Seoul National University Hospital).")
        for name, t in bundle["test_results"].items():
            st.markdown(f"- **{label(name)}:** the AI model scored AUROC {t['auroc']:.2f} when tested on "
                        f"patients it never saw, vs. {t['asa_auroc']:.2f} for the ASA score alone. {t['verdict']}."
                        + (" So the app gives no personal estimate for this outcome, and shows what happened to "
                           "past patients with the same bedside score instead." if name in weak_outcomes else ""))
        st.markdown("- AUROC is the chance the model gives a higher risk to a patient who had the outcome than "
                    "to one who didn't (0.5 = coin flip, 1.0 = perfect).")
        st.markdown("- **High** risk means among the riskiest 5% of patients in the data and at least twice the "
                    "average risk; **Elevated** means among the riskiest 20% and above the average.")
        st.markdown("- This app uses a simpler 15-input version of the project's model, so its scores differ "
                    "slightly from the full model's. Blank lab values are allowed. Adults only.")


# Made-up example patients (not real people), so nobody needs to type in a real person's details
DEFAULTS = dict(age=60, sex="F", height=165.0, weight=65.0, asa=2, department=None, approach=None,
                emergency=False, alb=None, hb=None, cr=None, na=None, plt=None, surgery_min=120, ebl=100,
                transfusion=False)
EXAMPLES = {
    "Enter my own values": DEFAULTS,
    "Made-up example: lower risk (planned keyhole surgery)": dict(
        DEFAULTS, age=45, height=160.0, weight=58.0, asa=1, department="General surgery", approach="Videoscopic",
        alb=4.3, hb=13.5, cr=0.8, na=140.0, plt=250.0, surgery_min=90, ebl=50),
    "Made-up example: higher risk (emergency open surgery)": dict(
        DEFAULTS, age=78, sex="M", height=168.0, weight=60.0, asa=4, department="General surgery", approach="Open",
        emergency=True, alb=2.8, hb=9.2, cr=1.6, na=132.0, plt=120.0, surgery_min=240, ebl=800, transfusion=True),
}
USER_RESEARCH = "A student, teacher, judge or researcher exploring this project"
USER_PATIENT = "A patient, or someone in a patient's family"


def pick(choices, value):
    """Position of value in a selectbox's choices (the first choice if it isn't there)."""
    return choices.index(value) if value in choices else 0


st.title("Surgical risk estimator")
st.caption("Estimates an adult patient's risk using information known by the end of surgery.")
st.warning(
    "**Student research project, not medical advice.** This model was built from past surgeries at one "
    "hospital in South Korea and has not been tested on other patients. Don't use it to make care "
    "decisions, and don't type in names or anything else that could identify a real person.")

who = st.radio("Who is using this?", [USER_RESEARCH, USER_PATIENT], index=None)
if who is None:
    st.caption("Choose one to continue.")
    show_about()
    st.stop()
if who == USER_PATIENT:
    st.info("This demo can't tell you anything about your own surgery or anyone else's: it was built for a "
            "school research project from one hospital's past patients. If you're worried about an operation, "
            "please talk to the surgeon or the care team, who know the whole picture.")
    show_about()
    st.stop()

example = st.selectbox("Start from", list(EXAMPLES), help="The examples are made up, not real patients.")
v, ex = EXAMPLES[example], list(EXAMPLES).index(example)   # ex in each key: picking an example refills the form

with st.form("patient"):
    st.subheader("Before surgery")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age (years)", min_value=18, max_value=100, value=v["age"], key=f"age{ex}")
    sex = c2.selectbox("Sex", ["F", "M"], index=pick(["F", "M"], v["sex"]), key=f"sex{ex}",
                       format_func=lambda s: {"F": "Female", "M": "Male"}[s])
    height = c1.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=v["height"], key=f"ht{ex}")
    weight = c2.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=v["weight"], key=f"wt{ex}")
    asa = c1.selectbox("ASA physical status", [1, 2, 3, 4, 5], index=v["asa"] - 1, key=f"asa{ex}",
                       help="1 healthy, 2 mild disease, 3 severe disease, 4 severe disease that is a constant "
                            "threat to life, 5 not expected to survive without the operation")
    departments, approaches = options("department"), options("approach")
    department = c2.selectbox("Surgical department", departments, index=pick(departments, v["department"]),
                              key=f"dept{ex}")
    approach = c1.selectbox("Surgical approach", approaches, index=pick(approaches, v["approach"]),
                            key=f"appr{ex}")
    emergency = c2.checkbox("Emergency surgery", value=v["emergency"], key=f"emop{ex}")

    st.markdown("**Pre-op lab results** (leave blank if unknown)")
    c3, c4 = st.columns(2)
    alb = c3.number_input("Albumin (g/dL)", min_value=0.5, max_value=7.0, value=v["alb"], step=0.1, key=f"alb{ex}")
    hb = c4.number_input("Hemoglobin (g/dL)", min_value=2.0, max_value=25.0, value=v["hb"], step=0.1, key=f"hb{ex}")
    cr = c3.number_input("Creatinine (mg/dL)", min_value=0.1, max_value=20.0, value=v["cr"], step=0.1, key=f"cr{ex}")
    na = c4.number_input("Sodium (mmol/L)", min_value=100.0, max_value=180.0, value=v["na"], step=1.0, key=f"na{ex}")
    plt_count = c3.number_input("Platelets (x1000 per µL)", min_value=1.0, max_value=1500.0, value=v["plt"],
                                step=1.0, key=f"plt{ex}")

    st.subheader("During surgery")
    c5, c6 = st.columns(2)
    surgery_min = c5.number_input("Surgery length (minutes)", min_value=5, max_value=1500, value=v["surgery_min"],
                                  key=f"dur{ex}")
    ebl = c6.number_input("Blood loss (mL)", min_value=0, max_value=20000, value=v["ebl"], key=f"ebl{ex}")
    transfusion = c5.checkbox("Blood or plasma transfusion given", value=v["transfusion"], key=f"rbc{ex}")

    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    inputs = {"age": age, "sex": sex, "bmi": weight / (height / 100) ** 2, "asa": asa, "emop": int(emergency),
              "department": department, "approach": approach, "preop_alb": alb, "preop_hb": hb,
              "preop_cr": cr, "preop_na": na, "preop_plt": plt_count, "surgery_min": surgery_min,
              "intraop_ebl": ebl, "any_transfusion": int(transfusion)}
    risks = predict_risks(bundle, inputs)
    shown = [name for name in risks if name not in weak_outcomes]

    # Bedside score: the points checklist
    items = items_from_inputs(age, asa, emergency, approach, alb=alb, hb=hb, cr=cr, na=na, plt=plt_count)
    ticked = {k: bundle["points"].get(k, 0) for k, on in items.items() if on and bundle["points"].get(k, 0) > 0}
    total = sum(ticked.values())
    blank = [item for item, value in zip(LAB_ITEMS, (alb, hb, cr, na, plt_count)) if value is None]
    max_total = total + sum(bundle["points"].get(item, 0) for item in blank)
    group, group_label = score_group(total)

    st.subheader("Estimated risk")
    if shown:
        for box, name in zip(st.columns(len(shown)), shown):
            p, base = risks[name], bundle["base_rate"][name]
            tier = risk_level(p, *bundle["risk_cutoffs"][name], base)
            box.metric(label(name), f"{p:.1%}")
            box.caption(f"{tier} risk: {p / base:.1f}x the average patient ({base:.1%})")
            box.caption("From the AI model.")
    for name in weak_outcomes:
        st.caption(f"No personal estimate for {label(name).lower()}: in testing, the AI model was no "
                   "better than the ASA score. See what happened to similar past patients below.")
    if blank:
        st.caption(f"⚠️ {len(blank)} lab result{'' if len(blank) == 1 else 's'} left blank "
                   f"{'is' if len(blank) == 1 else 'are'} treated as normal, which can make these numbers too low.")

    st.subheader(f"Bedside score: {total} point{'' if total == 1 else 's'}")
    st.write(", ".join(f"{k} (+{v})" for k, v in ticked.items()) if ticked else "No checklist items apply.")
    if max_total > total:
        st.caption(f"If the blank lab results were abnormal, the score could be up to {max_total} points.")
    if group:
        st.caption(f"Past patients with a score of {group_label} (a group average, not a personal estimate): "
                   f"{group['death_rate']:.1%} of {group['patients']:,} died in the hospital, and "
                   f"{group['combo_rate']:.1%} died or stayed {bundle['long_stay_days']}+ days after surgery.")

show_about()
