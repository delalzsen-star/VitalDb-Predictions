"""Optional: minutes of low blood pressure (mean arterial pressure < 65 mmHg) during surgery.

Downloads each surgery's blood-pressure recording from VitalDB (slow: about 10-20 minutes per 1,500 cases).
Progress is saved to a CSV file, so an interrupted run picks up where it stopped.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .models import SEED, cv_risk
from .stats import compare_auroc, verdict

BP_COLUMNS = ["map_minutes_below_65", "map_pct_time_below_65", "map_mean"]
TRACKS = [("Solar8000/ART_MBP", "arterial line"), ("Solar8000/NIBP_MBP", "cuff")]


def bp_features(caseid, tracks_available, load_case):
    """Low-blood-pressure features for one surgery. The arterial line is used when there is one, else the cuff."""
    out = {"caseid": caseid, "bp_source": "none", **{c: np.nan for c in BP_COLUMNS}}
    for tname, source in TRACKS:
        if tname not in tracks_available:
            continue
        mbp = pd.Series(np.asarray(load_case(caseid, [tname], interval=10), dtype=float).ravel())  # every 10 s
        mbp = mbp.where((mbp >= 20) & (mbp <= 200))                     # drop impossible readings
        if source == "cuff":
            mbp = mbp.ffill(limit=60)                                   # a cuff reading lasts up to 10 min
        else:
            mbp = mbp.rolling(6, min_periods=3, center=True).median()   # smooth 1-minute spikes
        if mbp.notna().sum() < 6:
            continue
        below = (mbp < 65).sum()
        out.update(bp_source=source, map_minutes_below_65=below * 10 / 60,
                   map_pct_time_below_65=100 * below / mbp.notna().sum(), map_mean=mbp.mean())
        return out
    return out


def download_bp(caseids, df_trks, cache="bp_features.csv", max_cases=1500, workers=8, log=print, load_case=None):
    """Blood-pressure features for a random sample of `max_cases` surgeries (None = all), cached in `cache`."""
    if load_case is None:
        import vitaldb
        load_case = vitaldb.load_case
    tracks = df_trks.groupby("caseid")["tname"].apply(set)
    done = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=["caseid"])
    wanted = pd.Series(caseids).sample(frac=1.0, random_state=SEED).to_numpy()   # random order, fixed seed
    if max_cases is not None:
        wanted = wanted[:max_cases]
    already = set(done["caseid"])
    todo = [int(c) for c in wanted if c not in already]
    log(f"{len(todo)} cases to download ({len(done)} already saved)")

    new_rows, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(bp_features, c, tracks.get(c, set()), load_case): c for c in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                new_rows.append(fut.result())
            except Exception:
                new_rows.append({"caseid": futures[fut], "bp_source": "error"})
            if k % 100 == 0 or k == len(todo):
                done = pd.concat([done, pd.DataFrame(new_rows)], ignore_index=True)
                done.to_csv(cache, index=False)
                new_rows = []
                log(f"  {k}/{len(todo)} done, {time.time() - t0:.0f} s")
    bp = pd.read_csv(cache).drop_duplicates("caseid")
    return bp[bp["caseid"].isin(wanted) & (bp["bp_source"] != "error")]


def blood_pressure_test(ds, bp, min_events=10, log=print):
    """Fair test: the same patients, with vs. without the blood-pressure features."""
    sub = ds.data["caseid"].isin(bp["caseid"]).to_numpy()
    aligned = ds.data.loc[sub, ["caseid"]].merge(bp, on="caseid", how="left")
    X_without = ds.X_end.loc[sub]
    X_with = X_without.copy()
    for c in BP_COLUMNS:
        X_with[c] = pd.to_numeric(aligned[c], errors="coerce").to_numpy()
    X_with["bp_source"] = aligned["bp_source"].fillna("none").astype(str).to_numpy()

    rows = []
    for name, y_all in ds.outcomes.items():
        m = ~np.isnan(y_all[sub])
        yv, gv = y_all[sub][m].astype(int), ds.groups[sub][m]
        if yv.sum() < min_events:
            log(f"{name}: only {yv.sum()} events in this sample; download more cases to test it.")
            continue
        without, _ = cv_risk(X_without.loc[m], yv, gv, "Gradient boosting")
        with_bp, _ = cv_risk(X_with.loc[m], yv, gv, "Gradient boosting")
        d, lo, hi = compare_auroc(yv, with_bp, without)
        rows.append({"Outcome": name, "Cases": len(yv), "Events": int(yv.sum()),
                     "AUROC without BP": round(roc_auc_score(yv, without), 3),
                     "AUROC with BP": round(roc_auc_score(yv, with_bp), 3),
                     "Difference (95% range)": f"{d:+.3f} ({lo:+.3f} to {hi:+.3f})",
                     "Verdict": verdict(lo, hi, "Adding blood pressure", "leaving it out")})
    return pd.DataFrame(rows)
