"""FAKE data with VitalDB's exact table layout, for testing that the code runs. Its numbers mean nothing."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

def make_fake_tables(N=6388, seed=0):
    """(df_cases, df_labs, df_trks) with about 1% deaths, mixed-type columns and leaky post-op labs."""
    rng = np.random.default_rng(seed)
    subj = rng.integers(1, int(N * 0.95) + 2, N)
    age = np.clip(rng.normal(58, 14, N), 18, 92).round()
    sex = rng.choice(["M", "F"], N)
    height = rng.normal(163, 9, N).round(1); weight = rng.normal(62, 11, N).round(1)
    asa = rng.choice([1., 2., 3., 4., 5., np.nan], N, p=[.22, .55, .18, .03, .005, .015])
    emop = (rng.random(N) < .12).astype(int)
    dept = rng.choice(["General surgery", "Thoracic surgery", "Urology", "Gynecology"], N, p=[.6, .2, .12, .08])
    optype = rng.choice(["Colorectal", "Stomach", "Biliary/Pancreas", "Major resection", "Hepatic", "Thyroid", "Breast",
                         "Others", "Transplantation", "Vascular", "Minor resection"], N)
    dx = rng.choice([f"Diagnosis {i}" for i in range(400)], N)
    opname = rng.choice([f"Operation {i}" for i in range(250)], N)
    dur = np.clip(rng.lognormal(5, .6, N), 20, 900)
    opstart = rng.integers(600, 3000, N); opend = opstart + dur * 60
    anestart = -rng.integers(300, 1300, N); aneend = opend + rng.integers(300, 1500, N)
    caseend = aneend + rng.integers(-900, 900, N)
    adm = -rng.exponential(3, N) * 86400 - 3600
    alb = np.clip(rng.normal(4.0, .5, N), 1.5, 5.5)
    ebl = np.clip(rng.lognormal(5, 1.2, N), 0, 8000).round()
    rbc = (rng.random(N) < .08) * rng.integers(1, 6, N)
    approach = rng.choice(["Open", "Videoscopic", "Robotic"], N)
    base = (.04 * (age - 58) + .9 * (np.nan_to_num(asa, nan=2) - 2) + 1.3 * emop + .002 * dur
            - 1.0 * (alb - 4) + .8 * (rbc > 0) + .4 * (approach == "Open"))
    b = brentq(lambda c: (1 / (1 + np.exp(-(base + c)))).mean() - 0.009, -15, 0)
    rng2 = np.random.default_rng(5)
    death = (rng2.random(N) < 1 / (1 + np.exp(-(base + b)))).astype(float)
    icu = np.where(death == 1, rng2.integers(1, 30, N), (rng2.random(N) < .1) * rng2.integers(1, 5, N))
    los_days = rng2.exponential(6, N) * np.exp(0.25 * base - 0.25 * base.mean())     # sicker -> longer stay
    dis = opend + los_days * 86400

    df_cases = pd.DataFrame({
        "caseid": np.arange(1, N + 1), "subjectid": subj, "casestart": 0, "caseend": caseend, "anestart": anestart,
        "aneend": aneend.astype(float), "opstart": opstart, "opend": opend, "adm": adm.round(), "dis": dis.round(),
        "icu_days": icu, "death_inhosp": death, "age": age, "sex": sex, "height": height, "weight": weight,
        "bmi": (weight / (height / 100) ** 2).round(1), "asa": asa, "emop": emop, "department": dept, "optype": optype,
        "dx": dx, "opname": opname, "approach": approach,
        "position": rng.choice(["Supine", "Lithotomy", "Prone", "Left lateral decubitus"], N),
        "ane_type": rng.choice(["General", "Spinal", "Sedationalgesia"], N, p=[.92, .05, .03]),
        "preop_htn": rng.integers(0, 2, N), "preop_dm": rng.integers(0, 2, N),
        "preop_ecg": rng.choice(["Normal Sinus Rhythm", "Atrial fibrillation", "Sinus bradycardia", None], N, p=[.85, .05, .05, .05]),
        "preop_pft": rng.choice(["Normal", "Mild obstructive", "Mixed or pure restrictive", None], N),
    })
    for c, mu, sd in [("hb", 13, 1.8), ("plt", 240, 70), ("pt", 100, 12), ("aptt", 32, 4), ("na", 140, 3), ("k", 4.2, .4), ("gluc", 110, 30)]:
        df_cases[f"preop_{c}"] = rng.normal(mu, sd, N).round(1)
    df_cases["preop_alb"] = alb.round(1)
    for c, mu, sd in [("ast", 25, 15), ("alt", 22, 15), ("bun", 15, 6), ("cr", .9, .4), ("ph", 7.4, .04), ("hco3", 24, 3),
                      ("be", 0, 2.5), ("pao2", 90, 20), ("paco2", 40, 5), ("sao2", 97, 2)]:
        v = rng.normal(mu, sd, N).round(2)
        v[rng.random(N) < (.8 if c in ("ph", "hco3", "be", "pao2", "paco2", "sao2") else .05)] = np.nan
        df_cases[f"preop_{c}"] = v
    cormack = rng.choice(["1", "2", "2a", "3", None], N).astype(object); cormack[:50] = 1   # mixed types on purpose
    df_cases["cormack"] = cormack
    df_cases["airway"] = rng.choice(["Orotracheal", "Nasotracheal", None], N, p=[.85, .05, .1])
    df_cases["tubesize"] = rng.choice([6.5, 7.0, 7.5, np.nan], N)
    df_cases["dltubesize"] = rng.choice(["35Fr", "37Fr", None], N, p=[.05, .05, .9])
    df_cases["lmasize"] = rng.choice([3., 4., np.nan], N, p=[.03, .03, .94])
    for c in ["iv1", "iv2"]: df_cases[c] = rng.choice(["18G", "20G", "16G", None], N)
    for c in ["aline1", "aline2"]: df_cases[c] = rng.choice(["Rt. radial", "Lt. radial", None], N, p=[.2, .1, .7])
    for c in ["cline1", "cline2"]: df_cases[c] = rng.choice(["Rt. IJV", "Lt. subclavian", None], N, p=[.1, .03, .87])
    df_cases["intraop_ebl"] = ebl; df_cases["intraop_uo"] = rng.lognormal(5, 1, N).round()
    df_cases["intraop_rbc"] = rbc; df_cases["intraop_ffp"] = (rng.random(N) < .03) * rng.integers(1, 4, N)
    df_cases["intraop_crystalloid"] = rng.normal(1500, 600, N).round().clip(0)
    df_cases["intraop_colloid"] = (rng.random(N) < .2) * 500
    for c in ["ppf", "mdz", "ftn", "rocu", "vecu", "eph", "phe", "epi", "ca"]:
        df_cases[f"intraop_{c}"] = (rng.random(N) < .4) * rng.integers(1, 200, N)
    df_cases["intraop_mdz"] = df_cases["intraop_mdz"].astype(float)
    assert df_cases.shape[1] == 74

    names = ["wbc", "hb", "hct", "plt", "na", "k", "cl", "gluc", "alb", "bun", "cr", "ast", "alt", "ph", "pao2", "paco2",
             "hco3", "be", "lac", "ica", "crp", "ptinr", "tbil"]
    rows = []
    for i in range(N):
        cid, d = i + 1, death[i]
        for nm in rng.choice(names, 14, replace=False):
            rows.append((cid, -int(rng.integers(1, 20)) * 86400, nm, rng.normal(5, 2)))
        if rng.random() < .3:
            for t in rng.uniform(anestart[i], caseend[i], rng.integers(1, 4)):
                for nm in ["ph", "pao2", "paco2", "hco3", "be", "lac", "hb", "k", "na", "ica", "gluc"]:
                    rows.append((cid, t, nm, rng.normal(5 + d, 2)))
        for k in range(int(rng.integers(1, 4)) + int(d) * 10):        # post-op labs: the leak
            for nm in ["lac", "cr", "wbc", "hb"]:
                rows.append((cid, caseend[i] + (k + 1) * 86400, nm, rng.normal(5 + 4 * d, 2)))
    df_labs = pd.DataFrame(rows, columns=["caseid", "dt", "name", "result"])
    df_labs["result"] = df_labs["result"].round(2).astype(object)
    df_labs.loc[df_labs.sample(min(500, len(df_labs) // 50), random_state=1).index, "result"] = "<0.5"   # text results, as in real data

    rng_t = np.random.default_rng(11)
    trk = []
    for cid in df_cases["caseid"]:
        if rng_t.random() < 0.95: trk.append((cid, "Solar8000/NIBP_MBP"))
        if rng_t.random() < 0.30: trk.append((cid, "Solar8000/ART_MBP"))
        trk.append((cid, "Orchestra/PPF20_RATE"))
    df_trks = pd.DataFrame(trk, columns=["caseid", "tname"])
    return df_cases, df_labs, df_trks


def fake_load_case_factory():
    """A stand-in for vitaldb.load_case: fake blood-pressure recordings, with an occasional download failure."""
    def load_case(caseid, tnames, interval=1):
        r = np.random.default_rng(int(caseid))
        n = int(r.integers(600, 2400))
        if tnames[0].endswith("ART_MBP"):
            v = r.normal(78, 12, n); v[r.random(n) < 0.01] = 300           # spikes to be filtered
        else:
            v = np.full(n, np.nan); v[::30] = r.normal(80, 14, len(v[::30]))
        if int(caseid) % 997 == 0:
            raise ConnectionError("simulated download failure")
        return v.reshape(-1, 1)
    return load_case


def write_fake_tables(folder, N=1500, seed=0):
    """Save fake cases/labs/trks tables where vitaldb_risk.data.load_tables looks for its cache."""
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in zip(("cases", "labs", "trks"), make_fake_tables(N, seed)):
        df.to_csv(folder / f"{name}.csv.gz", index=False)
    return folder
