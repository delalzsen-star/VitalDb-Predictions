"""Loading the VitalDB tables, plus readable names for drug and lab codes."""
from pathlib import Path

import pandas as pd

API_URL = "https://api.vitaldb.net"
TABLES = ("cases", "labs", "trks")

# Human-readable names for common Orchestra infusion-pump tracks
DRUG_MAP = {
    "Orchestra/PPF20_RATE": "Propofol (20 mg/mL)",
    "Orchestra/RFTN20_RATE": "Remifentanil (20 mcg/mL)",
    "Orchestra/RFTN50_RATE": "Remifentanil (50 mcg/mL)",
    "Orchestra/DEX2_RATE": "Dexmedetomidine (2 mcg/mL)",
    "Orchestra/DEX4_RATE": "Dexmedetomidine (4 mcg/mL)",
    "Orchestra/NOR_RATE": "Norepinephrine",
    "Orchestra/EPI_RATE": "Epinephrine",
    "Orchestra/PHE_RATE": "Phenylephrine",
    "Orchestra/DOPA_RATE": "Dopamine",
    "Orchestra/DOBU_RATE": "Dobutamine",
    "Orchestra/ROCU_RATE": "Rocuronium",
    "Orchestra/VECU_RATE": "Vecuronium",
    "Orchestra/NTG_RATE": "Nitroglycerin",
    "Orchestra/SNP_RATE": "Sodium Nitroprusside",
}

# Human-readable names for lab codes
LAB_MAP = {
    "wbc": "WBC (x10³/µL)", "hb": "Hemoglobin (g/dL)", "hct": "Hematocrit (%)",
    "plt": "Platelets (x10³/µL)", "na": "Sodium (mmol/L)", "k": "Potassium (mmol/L)",
    "cl": "Chloride (mmol/L)", "gluc": "Glucose (mg/dL)", "alb": "Albumin (g/dL)",
    "bun": "BUN (mg/dL)", "cr": "Creatinine (mg/dL)", "ast": "AST (IU/L)",
    "alt": "ALT (IU/L)", "ph": "Arterial pH", "pao2": "PaO₂ (mmHg)",
    "paco2": "PaCO₂ (mmHg)", "hco3": "HCO₃⁻ (mmol/L)", "be": "Base Excess (mmol/L)",
    "lac": "Lactate (mmol/L)", "ica": "Ionized Ca (mmol/L)",
}


def load_tables(cache_dir="data", names=TABLES, refresh=False):
    """Return {"cases": ..., "labs": ..., "trks": ...} as DataFrames.

    Each table is downloaded once from the VitalDB web API and saved in `cache_dir`,
    so later runs read the local copy. Pass cache_dir=None to always download.
    """
    cache = Path(cache_dir) if cache_dir else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name in names:
        path = cache / f"{name}.csv.gz" if cache is not None else None
        if path is not None and path.exists() and not refresh:
            tables[name] = pd.read_csv(path)
        else:
            tables[name] = pd.read_csv(f"{API_URL}/{name}")
            if path is not None:
                tables[name].to_csv(path, index=False)
    return tables
