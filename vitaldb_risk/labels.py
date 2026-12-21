"""Readable names for model inputs, used in charts and reports."""
from .data import LAB_MAP

NICE = {
    "age": "Age", "sex": "Sex", "height": "Height", "weight": "Weight", "bmi": "BMI",
    "asa": "ASA physical status", "emop": "Emergency operation", "department": "Department",
    "optype": "Operation type", "dx": "Diagnosis", "opname": "Operation name", "approach": "Surgical approach",
    "position": "Patient position", "ane_type": "Anesthesia type", "preop_days_in_hospital": "Days in hospital before surgery",
    "preop_htn": "Hypertension", "preop_dm": "Diabetes", "preop_ecg": "Pre-op ECG", "preop_pft": "Pre-op lung function",
    "preop_hb": "Pre-op hemoglobin", "preop_plt": "Pre-op platelets", "preop_pt": "Pre-op PT (%)",
    "preop_aptt": "Pre-op aPTT", "preop_na": "Pre-op sodium", "preop_k": "Pre-op potassium",
    "preop_gluc": "Pre-op glucose", "preop_alb": "Pre-op albumin", "preop_ast": "Pre-op AST", "preop_alt": "Pre-op ALT",
    "preop_bun": "Pre-op BUN", "preop_cr": "Pre-op creatinine", "preop_ph": "Pre-op pH", "preop_hco3": "Pre-op bicarbonate",
    "preop_be": "Pre-op base excess", "preop_pao2": "Pre-op PaO2", "preop_paco2": "Pre-op PaCO2", "preop_sao2": "Pre-op SaO2",
    "surgery_min": "Surgery length (min)", "anesthesia_min": "Anesthesia length (min)",
    "blood_loss_ml_per_kg": "Blood loss (mL/kg)", "urine_ml_per_kg_per_hr": "Urine output (mL/kg/h)",
    "any_transfusion": "Any transfusion", "lab_or_n_draws": "Number of OR lab draws",
    "intraop_ebl": "Blood loss (mL)", "intraop_uo": "Urine output (mL)", "intraop_rbc": "Red cell units given",
    "intraop_ffp": "Plasma units given", "intraop_crystalloid": "Crystalloid fluid (mL)", "intraop_colloid": "Colloid fluid (mL)",
    "intraop_ppf": "Propofol bolus", "intraop_mdz": "Midazolam", "intraop_ftn": "Fentanyl", "intraop_rocu": "Rocuronium",
    "intraop_vecu": "Vecuronium", "intraop_eph": "Ephedrine", "intraop_phe": "Phenylephrine",
    "intraop_epi": "Epinephrine", "intraop_ca": "Calcium chloride",
    "cormack": "Cormack grade (airway difficulty)", "airway": "Airway route", "tubesize": "Breathing tube size",
    "dltubesize": "Double-lumen tube size", "lmasize": "Laryngeal mask size", "iv1": "IV line 1", "iv2": "IV line 2",
    "aline1": "Arterial line 1", "aline2": "Arterial line 2", "cline1": "Central line 1", "cline2": "Central line 2",
    "map_minutes_below_65": "Minutes of low blood pressure", "map_pct_time_below_65": "% of time with low blood pressure",
    "map_mean": "Average blood pressure (MAP)", "bp_source": "Blood pressure source",
}


def nice(col):
    if col in NICE:
        return NICE[col]
    for prefix, label in [("lab_pre_last_", "Pre-op lab"), ("lab_or_min_", "OR lab, lowest"),
                          ("lab_or_max_", "OR lab, highest"), ("lab_or_last_", "OR lab, last")]:
        if col.startswith(prefix):
            code = col[len(prefix):]
            return f"{label}: {LAB_MAP.get(code, code)}"
    return col.replace("_", " ").capitalize()
