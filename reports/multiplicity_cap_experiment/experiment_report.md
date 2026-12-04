# Multiplicity-Cap Training Experiment

## Scope

- Training data only.
- The official test CSV was not opened or used.
- Existing model bundle and official evaluation reports were not modified.
- No production module was changed.
- Cap C: 5 observations per identical raw-feature group.

## Controls

- RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
- 5 outer grouped folds; 5 inner grouped folds inside each outer training partition
- StratifiedGroupKFold(5, shuffle=True, random_state=42)
- Inner predictions select thresholds for at least 95% and 90% attack recall.
- Selected thresholds are applied only to the untouched outer validation fold.
- Feature groups hash canonical raw values excluding id, label, and attack_cat.
- Every candidate uses a fresh fitted Preprocessor per fit partition.

## Dataset treatment

| Candidate | Rows | Normal | Attack | Unique groups | Repeated groups | Extra duplicate rows | Maximum multiplicity |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_current_cleaned | 100811 | 51661 | 49150 | 100811 | 0 | 0 | 1 |
| B_full_multiplicity | 174401 | 55604 | 118797 | 100811 | 9519 | 73590 | 415 |
| C_capped_multiplicity_5 | 123756 | 54212 | 69544 | 100811 | 9519 | 22945 | 5 |

## OOF ranking

| Candidate | AP | ROC-AUC | Runtime seconds |
|---|---:|---:|---:|
| A_current_cleaned | 0.984111 | 0.986008 | 331.6 |
| B_full_multiplicity | 0.996430 | 0.993255 | 384.6 |
| C_capped_multiplicity_5 | 0.990442 | 0.988741 | 317.6 |

## Nested outer-fold results

### A_current_cleaned

#### Recall floor 0.95

| Fold | Threshold | FPR | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.499070 | 0.086043 | 0.947609 | 0.912877 | 0.929919 |
| 2 | 0.499738 | 0.084688 | 0.952187 | 0.914509 | 0.932968 |
| 3 | 0.499579 | 0.083712 | 0.952594 | 0.915437 | 0.933646 |
| 4 | 0.499727 | 0.089915 | 0.952187 | 0.909709 | 0.930464 |
| 5 | 0.490588 | 0.085947 | 0.955341 | 0.913610 | 0.934010 |

- Fold mean: FPR=0.086061, recall=0.951984, precision=0.913229, F1=0.932201
- Fold std: FPR=0.002110, recall=0.002484, precision=0.001958, F1=0.001684
- Pooled: TN=47215, FP=4446, FN=2360, TP=46790, FPR=0.086061, recall=0.951984, precision=0.913225, F1=0.932202

#### Recall floor 0.90

| Fold | Threshold | FPR | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.639938 | 0.047329 | 0.896745 | 0.947442 | 0.921396 |
| 2 | 0.634957 | 0.047619 | 0.901221 | 0.947385 | 0.923727 |
| 3 | 0.629885 | 0.048292 | 0.903255 | 0.946790 | 0.924511 |
| 4 | 0.639156 | 0.053039 | 0.901322 | 0.941752 | 0.921094 |
| 5 | 0.629977 | 0.050329 | 0.908850 | 0.944997 | 0.926571 |

- Fold mean: FPR=0.049322, recall=0.902279, precision=0.945673, F1=0.923460
- Fold std: FPR=0.002134, recall=0.003919, precision=0.002151, F1=0.002035
- Pooled: TN=49113, FP=2548, FN=4803, TP=44347, FPR=0.049322, recall=0.902279, precision=0.945666, F1=0.923463

### B_full_multiplicity

#### Recall floor 0.95

| Fold | Threshold | FPR | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.652097 | 0.048741 | 0.949663 | 0.976543 | 0.962916 |
| 2 | 0.659897 | 0.046489 | 0.946504 | 0.977527 | 0.961765 |
| 3 | 0.650051 | 0.044510 | 0.953533 | 0.978618 | 0.965913 |
| 4 | 0.649655 | 0.045230 | 0.951010 | 0.978224 | 0.964425 |
| 5 | 0.649952 | 0.043162 | 0.953660 | 0.979255 | 0.966288 |

- Fold mean: FPR=0.045626, recall=0.950874, precision=0.978033, F1=0.964261
- Fold std: FPR=0.001893, recall=0.002661, precision=0.000933, F1=0.001726
- Pooled: TN=53067, FP=2537, FN=5836, TP=112961, FPR=0.045626, recall=0.950874, precision=0.978034, F1=0.964263

#### Recall floor 0.90

| Fold | Threshold | FPR | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.829804 | 0.015827 | 0.904293 | 0.991875 | 0.946061 |
| 2 | 0.838333 | 0.012859 | 0.899280 | 0.993352 | 0.943978 |
| 3 | 0.829330 | 0.013938 | 0.904668 | 0.992840 | 0.946705 |
| 4 | 0.828682 | 0.013218 | 0.903409 | 0.993198 | 0.946178 |
| 5 | 0.821661 | 0.014837 | 0.903195 | 0.992370 | 0.945685 |

- Fold mean: FPR=0.014136, recall=0.902969, precision=0.992727, F1=0.945722
- Fold std: FPR=0.001083, recall=0.001923, precision=0.000544, F1=0.000931
- Pooled: TN=54818, FP=786, FN=11527, TP=107270, FPR=0.014136, recall=0.902969, precision=0.992726, F1=0.945723

### C_capped_multiplicity_5

#### Recall floor 0.95

| Fold | Threshold | FPR | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.539256 | 0.080513 | 0.950176 | 0.938037 | 0.944067 |
| 2 | 0.539968 | 0.079690 | 0.952764 | 0.938793 | 0.945727 |
| 3 | 0.539911 | 0.074703 | 0.952905 | 0.942402 | 0.947624 |
| 4 | 0.539985 | 0.073141 | 0.949313 | 0.943345 | 0.946320 |
| 5 | 0.540037 | 0.072035 | 0.950392 | 0.944214 | 0.947293 |

- Fold mean: FPR=0.076016, recall=0.951110, precision=0.941358, F1=0.946206
- Fold std: FPR=0.003451, recall=0.001454, precision=0.002482, F1=0.001266
- Pooled: TN=50091, FP=4121, FN=3400, TP=66144, FPR=0.076016, recall=0.951110, precision=0.941351, F1=0.946205

#### Recall floor 0.90

| Fold | Threshold | FPR | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.699175 | 0.038274 | 0.901790 | 0.967973 | 0.933710 |
| 2 | 0.697082 | 0.037631 | 0.902150 | 0.968509 | 0.934152 |
| 3 | 0.689385 | 0.038642 | 0.905522 | 0.967801 | 0.935626 |
| 4 | 0.694573 | 0.036525 | 0.898627 | 0.969290 | 0.932622 |
| 5 | 0.691201 | 0.034219 | 0.903084 | 0.971311 | 0.935956 |

- Fold mean: FPR=0.037058, recall=0.902235, precision=0.968977, F1=0.934413
- Fold std: FPR=0.001591, recall=0.002225, precision=0.001277, F1=0.001235
- Pooled: TN=52203, FP=2009, FN=6799, TP=62745, FPR=0.037058, recall=0.902235, precision=0.968975, F1=0.934415

## Subgroup FPR

Subgroup FPR values are included in `subgroup_fpr.csv`.
At threshold 0.50 and at the nested 95%/90% target operating points.

## Interpretation

- Results are based only on training-fold OOF and nested outer-fold predictions.
- A candidate is not production-ready merely because it improves training-only OOF AP.
- Nested thresholds are independently selected for each outer training partition.
- Pooled and fold results should be interpreted together.
- No official-test labels, bundle, threshold, or reports were used or modified.

## Runtime

- Total elapsed seconds: 1348.4
- Python: 3.12.10
- pandas: 3.1.2
- NumPy: 2.5.5
- scikit-learn: 1.9.1
