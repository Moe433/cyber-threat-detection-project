# Cyber Threat Detection with Machine Learning (UNSW-NB15)

This repository contains a reproducible cybersecurity machine-learning pipeline
for binary network-traffic classification on UNSW-NB15. It separates Phase A
data preparation, grouped training and validation, and final official-test
evaluation.

This is a research portfolio project. It is not a production-deployed IDS.

## Repository status

- Candidate A: existing deduplicated training data.
- Candidate C: conflict-cleaned official training data with at most five
  observations retained per identical raw-feature group.
- Candidate C was evaluated separately using its own model bundle and report
  namespace, preserving the original Candidate A artifacts.
- A license has not yet been selected. Do not assume a license is granted
  until one is added explicitly.

## Architecture

1. `data-cleant.py`
   - Loads the official training and test CSVs separately.
   - Creates the existing cleaned training CSV.
   - Creates the Candidate C capped-multiplicity training CSV.
   - Preserves the official test except for missing-label rows.

2. `preprocessor.py`
   - Fits imputation, feature engineering, ordinal encoding, and scaling only
     from training/validation training partitions.
   - Excludes `id`, `label`, and `attack_cat` from features.
   - Supports unknown categories and missing values.

3. `train-model.py`
   - Uses `StratifiedGroupKFold(5, shuffle=True, random_state=42)`.
   - Keeps identical raw-feature groups within a fold.
   - Trains fixed Random Forest candidates with 100 trees.
   - Writes a complete pipeline bundle containing preprocessing and model state.

4. `metrics.py`
   - Loads a saved pipeline bundle.
   - Loads the official cleaned test CSV.
   - Never retrains or refits preprocessing.
   - Uses the saved 0.5 classification threshold.
   - Refuses to overwrite existing official-test outputs without `--force`.

## Candidate A measured results

Candidate A used the existing 100,811-row cleaned training CSV and the fixed
Random Forest:

- Training rows: 100,811
- Official-test rows: 82,332
- Accuracy: 0.869844
- ROC-AUC: 0.979622
- AP/PR-AUC: 0.983669
- False-positive rate: 0.271568
- False-negative rate: 0.014736

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0, normal | 0.975815 | 0.728432 | 0.834169 | 37,000 |
| 1, attack | 0.816347 | 0.985264 | 0.892887 | 45,332 |

These are measured Candidate A official-test results. They are not evidence
that false positives are resolved.

## Candidate C treatment

Candidate C starts from the original official training partition, removes
missing-label rows and complete conflicting-label feature groups, and retains
at most five observations per identical feature group. This cap is deterministic:
rows are grouped in original file order and only the first five rows in each
group are retained.

Nested training-only validation indicated improvement over Candidate A.
The existing Candidate A bundle and official reports remain unchanged.
Candidate C is evaluated separately.

Official Candidate C result:

- Accuracy: 0.870026
- ROC-AUC: 0.979988
- AP/PR-AUC: 0.983925
- False-positive rate: 27.2973%
- False-negative rate: 1.3258%

Candidate C did not materially reduce the false-positive rate. It should not
be described as an FPR fix or production-ready IDS.

## Candidate C measured results

Candidate C uses the cap-five training CSV and the same fixed Random Forest
configuration. It was evaluated once on the official test partition at threshold
`0.50`:

- Accuracy: 0.870026
- ROC-AUC: 0.979988
- AP/PR-AUC: 0.983925
- False-positive rate: 0.272973
- False-negative rate: 0.013258

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0, normal | 0.978146 | 0.727027 | 0.834096 | 37,000 |
| 1, attack | 0.815798 | 0.986742 | 0.893164 | 45,332 |

Candidate C improves attack recall slightly relative to Candidate A
(98.6742% versus 98.5264%) but raises the official false-positive rate
(27.2973% versus 27.1568%). The cap-five treatment therefore does not claim
to resolve or materially reduce the false-positive problem. Candidate A remains
the established comparison baseline.

## Setup

Python 3.12 is the verified environment. Install the pinned dependencies:

```powershell
python -m pip install -r requirements.txt
```

Place the official UNSW-NB15 files outside Git under `archive/`:

```text
archive/UNSW_NB15_training-set.csv
archive/UNSW_NB15_testing-set.csv
```

Do not commit raw or cleaned CSVs.

## Run the pipeline

Phase A:

```powershell
python data-cleant.py
```

Candidate A training:

```powershell
python train-model.py --candidate a
```

Candidate C training:

```powershell
python train-model.py --candidate c
```

Candidate C has already been officially evaluated on the untouched official
test partition. To intentionally rerun the evaluation and replace its existing
reports, use:

```powershell
python metrics.py --candidate c --force
```

Once `reports/candidate_c_test_metrics.json` exists, repeating the evaluation
requires `--force` and is not recommended without a documented release decision.

## Tests

```powershell
python -m unittest discover -s tests -v
python -m compileall -q train-model.py ml_pipeline.py metrics.py preprocessor.py data-cleant.py scripts tests
python smoke_check_phase_a.py
git diff --check
```

## Reports and artifacts

- Candidate A bundle: `artifacts/phase_b_pipeline.joblib`
- Candidate A reports: `reports/training_results.json`,
  `reports/training_report.md`, `reports/test_metrics.json`,
  `reports/test_report.md`, `reports/confusion_matrix.png`
- Candidate C bundle and reports use separate `candidate_c_*` names.
- Generated joblib bundles and reports should be reviewed before publication.

## Dataset attribution

The UNSW-NB15 dataset belongs to the UNSW Cyber Range Lab and UNSW. See:

- https://research.unsw.edu.au/projects/unsw-nb15-dataset

Its terms and permitted reuse should be reviewed separately before redistribution.
This repository does not assert rights to the dataset.

## Scope and limitations

- Official-test FPR and generalization have not been fully resolved.
- `attack_cat` is retained in cleaned data for reference but is not used as a
  binary model feature or for reliability claims.
- Nested grouped validation is training-only and does not prove official-test
  performance.
- There is no live packet capture or deployed IDS integration.
- No claim is made that the model is operationally safe for production use.
