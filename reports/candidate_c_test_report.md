# Final Official-Test Evaluation - Candidate C (capped multiplicity 5)

This is the final official-test evaluation. The test set was not used for model or threshold selection.

## Model and data

- Selected model: `RandomForestClassifier`
- Classification threshold: `0.5`
- Cleaned test rows: 82332
- Cleaned test SHA-256: `08513180415f605f3feaa7e7cc028e80fb3b39d2b467ebe2387bcca4cf3af33d`
- Model bundle SHA-256: `1a0064c113caab07a72e4978d0213ffd43a9fffa35dc379c9c5788e8eb9805e6`

## Metrics

- Accuracy: 0.870026
- ROC-AUC: 0.979988
- AP / PR-AUC: 0.983925
- Attack miss rate: 0.013258
- False-positive rate: 0.272973

## Per-class report

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 (normal) | 0.978146 | 0.727027 | 0.834096 | 37000 |
| 1 (attack) | 0.815798 | 0.986742 | 0.893164 | 45332 |

## Macro and weighted averages

- Macro precision/recall/F1: 0.896972/0.856885/0.863630
- Weighted precision/recall/F1: 0.888757/0.870026/0.866619

## Confusion matrix

|  | Predicted normal | Predicted attack |
|---|---|---|
| Actual normal | 26900 | 10100 |
| Actual attack | 601 | 44731 |

## Attack-category metadata

The following counts are descriptive only. Phase A may preserve arbitrary `attack_cat` metadata for identical feature/binary-label training rows, so these counts must not be interpreted as reliable per-category model performance.

| attack_cat | Count |
|---|---|
| Analysis | 677 |
| Backdoor | 583 |
| DoS | 4089 |
| Exploits | 11132 |
| Fuzzers | 6062 |
| Generic | 18871 |
| Normal | 37000 |
| Reconnaissance | 3496 |
| Shellcode | 378 |
| Worms | 44 |
