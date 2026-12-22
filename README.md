# Predicting surgical outcomes with VitalDB

A student research project for the Presidential SI Challenge. Using only what the care team knows **by the end of surgery**, can we spot the patients who will die in the hospital, or have a long and complicated recovery, *better than the ASA score doctors already use*?

> **Not a medical tool.** This is a student research project built on past surgeries from one hospital. It must not be used to make care decisions.

## What's here

| Path | What it is |
|---|---|
| `notebooks/02_risk_model.ipynb` | The whole analysis, step by step (opens in Google Colab) |
| `notebooks/01_explore_data.ipynb` | Exploring the data: one patient's timeline, lab trends, cohort lab plots |
| `notebooks/original/Delal_SI_Challenge.ipynb` | The original notebook (Version 1), kept unchanged with its outputs |
| `train.py` | Runs the whole analysis from the command line and saves the app's model |
| `app.py` | The Streamlit web app |
| `vitaldb_risk/` | The project's code, split by job (see below) |
| `tests/` | Automatic checks on **fake** data with VitalDB's layout (no internet needed) |

Inside `vitaldb_risk/`:

| File | Job |
|---|---|
| `data.py` | Download and cache the VitalDB tables; readable names for drugs and labs |
| `features.py` | Leak-free features, the two outcomes, and the original Version 1 table |
| `models.py` | Logistic regression, random forest, SVM, gradient boosting; patient-grouped cross-validation |
| `stats.py` | Confidence intervals, the paired AI-vs-ASA test, net benefit, flagging rules |
| `bedside.py` | The 11-item bedside points score |
| `evaluate.py` | The experiments (Steps 3–10) |
| `plots.py` | The result figures |
| `explore.py` | The exploration plots from the original notebook, cleaned up |
| `blood_pressure.py` | Optional: minutes of low blood pressure during surgery |
| `app_model.py` | The small 15-input model behind the web app |

## The data

[VitalDB](https://vitaldb.net): 6,388 non-cardiac surgeries at Seoul National University Hospital, public and de-identified. The code downloads three tables from VitalDB's web API (`cases`, `labs`, `trks`) and keeps a copy in `data/` (not committed).

Lee H-C, Park Y, Yoon SB, Yang SM, Park D, Jung C-W. VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients. *Scientific Data* 9, 279 (2022). https://doi.org/10.1038/s41597-022-01411-5

## How the analysis works

1. **Leak-free features.** Only information known by the end of surgery: patient facts, pre-op labs (up to 30 days before), labs drawn in the operating room, and what happened during surgery. `icu_days`, discharge time and labs drawn after surgery are never inputs.
2. **Two outcomes.** In-hospital death (about 1% of patients), and *death or a long hospital stay* (the longest 10% of survivors' stays), which has about 10 times more events and gives steadier results.
3. **Models vs. ASA.** Four models are compared with the ASA score alone. Every patient is scored by a model that never saw that patient (5-fold cross-validation, grouped by patient).
4. **Is it really better?** A paired bootstrap of the AUROC difference (AI minus ASA) with a 95% range, plus decision curves that show whether using the model would help.
5. **Bedside score.** An 11-item points checklist built by the AI from facts every hospital records, for hospitals without data systems. Older age and higher ASA bands never get fewer points than lower ones.
6. **Borrowing strength (Step 4b).** Deaths are rare, so the AI is also trained on the common outcome (death or long stay) and judged on death alone, the same way the bedside score learns.
7. **Leak check.** The original Version 1 table is re-tested the same way, to show how much the leaks changed the scores.
8. **Checks.** Calibration, confusion matrices when every rule flags the same number of patients, permutation importance for both outcomes, fairness by sex, age, emergency surgery and department, and a "new department" test.

### What changed from Version 1

The original notebook (kept in `notebooks/original/`) had three problems, fixed here:
- `icu_days` was an input. It is only known after the outcome, so the model was partly seeing the answer. (The drop list named `los_icu` and `los_postop`, which don't exist in the real table.)
- Lab averages included labs drawn days after surgery.
- The same patient could be in both the training and the test data, and the test set held only about 11 deaths.

## Running it

**In Google Colab (easiest):** open `notebooks/02_risk_model.ipynb` from GitHub in Colab (File → Open notebook → GitHub) and run the cells in order. The first cell copies this project into Colab and installs what it needs.

**On your own computer:**

```bash
pip install -r requirements-train.txt
python train.py            # everything, roughly 10-30 minutes depending on the computer
python train.py --quick    # skips the random forest and SVM
python train.py --blood-pressure 1500   # also tests low blood pressure on 1,500 cases (slow)
```

Tables go to `results/`, figures to `results/figures/`. `train.py` also saves the app's model (`surgery_risk_model.joblib`) and rewrites `requirements.txt` with the exact library versions it used.

**Checks:** `pytest -q` runs the whole pipeline and clicks through the app on fake data (about 3 minutes).

## The web app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app asks for 15 facts about a patient and shows both risks, a risk level, and the bedside score. If `surgery_risk_model.joblib` is missing, or was made with a different scikit-learn version, the app downloads VitalDB and trains its model on first start (about 1–3 minutes), then reuses it.

**Putting it online (Streamlit Community Cloud):** sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, choose **Create app**, pick this repository, branch `main`, main file `app.py`, and deploy. To use the model you trained in Colab instead of a fresh one, upload `surgery_risk_model.joblib` and the `requirements.txt` that Step 11 wrote, together, and pick the Python version Step 11 printed under **Advanced settings** when deploying.

## Limitations

- **One hospital, one country.** The "new department" test helps, but it doesn't replace testing on patients elsewhere.
- **Looking back, not forward.** The model was only tested on past patients.
- **"Long stay" is an imperfect stand-in for complications.** Some long stays happen for social or administrative reasons.
- **Few deaths.** About 60 deaths means wide confidence intervals for the death outcome; that's why the second outcome exists.
