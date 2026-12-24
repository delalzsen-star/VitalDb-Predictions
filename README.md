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
| `results/` | The real results: the run notebook with all outputs, and its charts in `results/figures/` |
| `surgery_risk_model.joblib` | The trained model the web app uses |

Inside `vitaldb_risk/`:

| File | Job |
|---|---|
| `data.py` | Download and cache the VitalDB tables; readable names for drugs and labs |
| `features.py` | Leak-free features, the two outcomes, and the original Version 1 table |
| `models.py` | Logistic regression, random forest, SVM, gradient boosting; patient-grouped cross-validation |
| `stats.py` | Confidence intervals, the paired AI-vs-ASA test, net benefit, flagging rules |
| `bedside.py` | The bedside points score |
| `evaluate.py` | The experiments (Steps 3–10) |
| `plots.py` | The result figures |
| `explore.py` | The exploration plots from the original notebook, cleaned up |
| `blood_pressure.py` | Optional: minutes of low blood pressure during surgery |
| `app_model.py` | The small 15-input model behind the web app |

## The data

[VitalDB](https://vitaldb.net): 6,388 non-cardiac surgeries at Seoul National University Hospital, public and de-identified. The code downloads three tables from VitalDB's web API (`cases`, `labs`, `trks`) and keeps a copy in `data/` (not committed).

Lee H-C, Park Y, Yoon SB, Yang SM, Park D, Jung C-W. VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients. *Scientific Data* 9, 279 (2022). https://doi.org/10.1038/s41597-022-01411-5

VitalDB data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project derives features and outcomes from the original tables and does not redistribute the raw data.

## Use of AI tools

Parts of this code, its tests, the web app and the project report were written with help from Claude (Anthropic), a generative AI assistant. Commits made with its help are labelled "Claude" or "Co-authored-by: Claude" in the history. All results come from running this code on VitalDB in Google Colab, except Step 4c, which Claude ran from this code at my request with the same package versions (`requirements.txt`); its table is in `results/simple_score_comparison.csv`.

## How the analysis works

1. **Leak-free features.** Only information known by the end of surgery: patient facts, pre-op labs (up to 30 days before), labs drawn in the operating room, and what happened during surgery. `icu_days`, discharge time and labs drawn after surgery are never inputs.
2. **Two outcomes.** In-hospital death (about 1% of patients), and *death or a long hospital stay* (the longest 10% of survivors' stays), which has about 10 times more events and gives steadier results.
3. **Models vs. ASA.** Four models are compared with the ASA score alone. Every patient is scored by a model that never saw that patient (5-fold cross-validation, grouped by patient).
4. **Is it really better?** A paired bootstrap of the AUROC difference (AI minus ASA) with a 95% range, plus decision curves that show whether using the model would help.
5. **Bedside score.** A points checklist (11 candidate items) built by the AI from facts every hospital records. It shows why a patient was flagged, but it needs the AI to build it and to check and update it for each hospital. Older age and higher ASA bands never get fewer points than lower ones.
6. **Borrowing strength (Step 4b).** Deaths are rare, so the AI is also trained on the common outcome (death or long stay) and judged on death alone, the same way the bedside score learns.
7. **A fairer comparator (Step 4c).** ASA alone is a low bar, so the AI and the bedside score are also compared with a simple score built from ASA, age and emergency surgery, the facts a doctor already has.
8. **Leak check.** The original Version 1 table is re-tested the same way, to show how much the leaks changed the scores.
9. **Checks.** Calibration, confusion matrices when every rule flags the same number of patients, permutation importance for both outcomes, fairness by sex, age, emergency surgery and department, and a "new department" test.

### What changed from Version 1

The original notebook (kept in `notebooks/original/`) had three problems, fixed here:
- `icu_days` was an input. It is only known after the outcome, so the model was partly seeing the answer. (The drop list named `los_icu` and `los_postop`, which don't exist in the real table.)
- Lab averages included labs drawn days after surgery.
- The same patient could be in both the training and the test data, and the test set held only about 11 deaths.

## Results

From the run in [`results/02_risk_model_results.ipynb`](results/02_risk_model_results.ipynb): 6,388 surgeries on 6,090 patients. 57 patients died in the hospital (0.9%), and 688 of 6,363 died or stayed 13 or more days after surgery (10.8%). Every patient was scored by a model that never saw them.

AUROC (0.5 = coin flip, 1.0 = perfect), with 95% confidence intervals:

| Model | In-hospital death | Death or long stay |
|---|---|---|
| ASA score alone (the baseline) | 0.685 (0.602–0.771) | 0.699 (0.678–0.720) |
| Logistic regression | 0.726 | 0.881 |
| **Random forest** (best AI) | 0.734 (0.641–0.824) | **0.887 (0.875–0.899)** |
| SVM | 0.656 | 0.873 |
| Gradient boosting | 0.679 | 0.886 |
| Gradient boosting, pre-op data only | 0.714 | 0.868 |
| **Bedside score** (10-item checklist) | **0.758 (0.677–0.839)** | 0.784 (0.763–0.805) |

**AI vs. ASA (paired test):**
- **Death or long stay:** the random forest is clearly better than ASA (+0.188; 95% range +0.169 to +0.207).
- **In-hospital death:** no clear difference (+0.049; 95% range −0.011 to +0.103), because 57 deaths are too few to be sure.
- **The bedside score** is clearly better than ASA for both outcomes: +0.072 for death (+0.021 to +0.125) and +0.085 for death or long stay (+0.065 to +0.107). It learns from the common outcome, which may be why its AUROC for death was higher than the AI models trained on deaths alone; that edge has not yet been tested head to head. Step 4b tests the idea on the AI.
- **A fairer comparator (Step 4c):** a simple score of ASA, age and emergency surgery beats ASA alone (0.729 vs 0.685 for death; 0.717 vs 0.699 for death or long stay). For death or long stay, the random forest (+0.170; +0.151 to +0.189) and the bedside score (+0.068; +0.049 to +0.086) are still clearly better than it. For death alone, no method is clearly better than the simple score, including Step 4b's gradient boosting (+0.048; −0.004 to +0.104).

![ROC and decision curves](results/figures/roc_and_decision_curves.png)

**Bedside score.** Add the points for each item that applies: ASA 4 or higher **4**, low albumin (<3.5 g/dL) **3**, emergency surgery **2**, ASA 3 **2**, age 65–74 **1**, age 75 or older **1**, open surgery **1**, anemia (hemoglobin <10 g/dL) **1**, low sodium (<135 mmol/L) **1**, low platelets (<150 ×1000/µL) **1**. Kidney problems got 0 points once the other items were counted.

| Score | Patients | Died in hospital | Died or stayed 13+ days |
|---|---|---|---|
| 0 | 1,620 | 0.4% | 2.9% |
| 1–2 | 3,227 | 0.3% | 5.7% |
| 3–4 | 799 | 0.9% | 16.1% |
| 5+ | 742 | 4.5% | 44.9% |

![Bedside score](results/figures/bedside_score.png)

**Other findings**
- **Catching deaths:** flagging the same 12% of patients as "ASA 3 or higher", the random forest catches 34 of 57 deaths and the bedside score 33; ASA catches 29.
- **The leaks:** `icu_days` and post-operative labs are known only after the outcome, so they were leaks by their timing. Re-tested the same way, Version 1 scored 0.720 for death (0.707 without `icu_days`) vs. 0.679 for the fixed Version 2; with 57 deaths, that gap is within chance.
- **New departments:** for death or long stay, the AI scored 0.79–0.95 on a department it never saw in training, vs. 0.45–0.71 for ASA.
- **Low blood pressure during surgery** gave no detectable improvement (1,500 cases; with only 14 deaths among them, too few to judge death).
- **The web app's 15-input model:** 0.88 vs. ASA's 0.70 for death or long stay (clearly better), but 0.66 vs. 0.69 for death (no clear difference). So the app gives no personal death estimate; it shows what happened to past patients with the same bedside score instead.

**Where it falls short:** predicting death is weak for planned surgeries (AUROC 0.54, 95% CI 0.41–0.69) and for patients under 65 (0.66), and strong for emergencies (0.83) and patients 65 and older (0.84). For death or long stay, every subgroup scored between 0.80 and 0.99.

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

The app first asks who is using it: patients and families are pointed to their care team instead of a form. Others can start from one of two made-up example patients or enter their own values. The app asks for 16 facts about a patient (height and weight become BMI, so the model uses 15). It gives a personal AI estimate of death or 13+ days in hospital after surgery, with a risk level, and the bedside score. For death it shows what happened to past patients with the same bedside score, because the app's AI model for death didn't beat ASA in testing. All five lab results must be filled in before the app gives an answer, so a missing result is never quietly counted as normal. It uses the trained `surgery_risk_model.joblib` in this repository. If that file is missing, or was made with a different scikit-learn version, the app downloads VitalDB and trains its model on first start (about 1–3 minutes), then reuses it.

**Putting it online (Streamlit Community Cloud):** sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, choose **Create app**, pick this repository, branch `main`, main file `app.py`, choose **Python 3.13** under **Advanced settings** (the version the model was trained with), and deploy. If you retrain, upload the new `surgery_risk_model.joblib` and the `requirements.txt` that Step 11 wrote together, and pick the Python version Step 11 printed.

## Limitations

- **One hospital, one country.** The "new department" test helps, but it doesn't replace testing on patients elsewhere.
- **Looking back, not forward.** The model was only tested on past patients.
- **"Long stay" is an imperfect stand-in for complications.** Some long stays happen for social or administrative reasons.
- **Few deaths.** About 60 deaths means wide confidence intervals for the death outcome; that's why the second outcome exists.
