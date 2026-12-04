# Final Official-Test Evaluation

This is the final official-test evaluation. The test set was not used for model or threshold selection.

## Model and data

- Selected model: `RandomForestClassifier`
- Classification threshold: `0.5`
- Cleaned test rows: 82332
- Cleaned test SHA-256: `08513180415f605f3feaa7e7cc028e80fb3b39d2b467ebe2387bcca4cf3af33d`
- Model bundle SHA-256: `c13b78cc13078ab6065d09c6110a28905a72f756e97c248e50248a094e08ade9`

## Metrics

- Accuracy: 0.869844
- ROC-AUC: 0.979622
- AP / PR-AUC: 0.983669
- Attack miss rate: 0.014736
- False-positive rate: 0.271568

## Per-class report

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 (normal) | 0.975815 | 0.728432 | 0.834169 | 37000 |
| 1 (attack) | 0.816347 | 0.985264 | 0.892887 | 45332 |

## Macro and weighted averages

- Macro precision/recall/F1: 0.896081/0.856848/0.863528
- Weighted precision/recall/F1: 0.888012/0.869844/0.866499

## Confusion matrix

|  | Predicted normal | Predicted attack |
|---|---|---|
| Actual normal | 26952 | 10048 |
| Actual attack | 668 | 44664 |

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
