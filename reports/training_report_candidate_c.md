# Phase B Training Report - C_capped_multiplicity_5

## Dataset

- Cleaned training rows: 123756
- Class 0: 54212
- Class 1 (attack): 69544
- SHA-256: `92e154909cfb75123d1aca8961f898e42ed3d0a879e67deb952bdd32bc051a91`
- Git commit: `db93123fdbd7f8fc93e5c0bfdc9801682e36f0d0`

## Cross-validation

- Split: StratifiedGroupKFold
- 5 folds, shuffled with random seed 42
- Stratified by binary `label` only
- Groups: SHA-256 hashes of canonical raw feature values excluding `id`, `label`, and `attack_cat`

| Fold | Train rows | Validation rows | Train 0/1 | Validation 0/1 | Shared groups |
|---|---|---|---|---|---|
| 1 | 99004 | 24752 | 43369/55635 | 10843/13909 | 0 |
| 2 | 99005 | 24751 | 43370/55635 | 10842/13909 | 0 |
| 3 | 99005 | 24751 | 43369/55636 | 10843/13908 | 0 |
| 4 | 99005 | 24751 | 43370/55635 | 10842/13909 | 0 |
| 5 | 99005 | 24751 | 43370/55635 | 10842/13909 | 0 |

| Model | Fold AP | Fold ROC-AUC | Fold Attack Precision | Fold Attack Recall | Fold Attack F1 | Fold Accuracy |
|---|---|---|---|---|---|---|
| DummyClassifier | 0.561934, 0.561957, 0.561917, 0.561957, 0.561957 | 0.500000, 0.500000, 0.500000, 0.500000, 0.500000 | 0.561934, 0.561957, 0.561917, 0.561957, 0.561957 | 1.000000, 1.000000, 1.000000, 1.000000, 1.000000 | 0.719536, 0.719555, 0.719522, 0.719555, 0.719555 | 0.561934, 0.561957, 0.561917, 0.561957, 0.561957 |
| DecisionTreeClassifier | 0.981571, 0.982953, 0.982033, 0.982940, 0.982886 | 0.980812, 0.982078, 0.982087, 0.981746, 0.982384 | 0.922585, 0.919263, 0.919072, 0.921555, 0.927688 | 0.933928, 0.943849, 0.948016, 0.940902, 0.938026 | 0.928222, 0.931394, 0.933319, 0.931128, 0.932828 | 0.918835, 0.921862, 0.923882, 0.921781, 0.924084 |
| RandomForestClassifier | 0.990470, 0.989777, 0.990520, 0.990298, 0.991230 | 0.988474, 0.988165, 0.988894, 0.988667, 0.989520 | 0.931453, 0.932589, 0.935689, 0.936740, 0.936345 | 0.959379, 0.960817, 0.961389, 0.958157, 0.961320 | 0.945210, 0.946492, 0.948365, 0.947327, 0.948668 | 0.937500, 0.938952, 0.941174, 0.940124, 0.941538 |
| HistGradientBoostingClassifier | 0.990034, 0.990328, 0.990845, 0.990558, 0.991009 | 0.987452, 0.988009, 0.988597, 0.988184, 0.988828 | 0.929523, 0.929960, 0.934885, 0.935733, 0.933865 | 0.957725, 0.963189, 0.959016, 0.958876, 0.959379 | 0.943414, 0.946283, 0.946797, 0.947163, 0.946450 | 0.935440, 0.938548, 0.939437, 0.939881, 0.938992 |

## Mean and standard deviation
| Model | AP mean | AP std | ROC-AUC mean | ROC-AUC std | Attack Precision mean/std | Attack Recall mean/std | Attack F1 mean/std | Accuracy mean/std |
|---|---|---|---|---|---|---|---|
| DummyClassifier | 0.561944 | 0.000016 | 0.500000 | 0.000000 | 0.561944/0.000016 | 1.000000/0.000000 | 0.719545/0.000013 | 0.561944/0.000016 |
| DecisionTreeClassifier | 0.982477 | 0.000571 | 0.981821 | 0.000544 | 0.922033/0.003129 | 0.940944/0.004821 | 0.931378/0.001783 | 0.922089/0.001894 |
| RandomForestClassifier | 0.990459 | 0.000467 | 0.988744 | 0.000456 | 0.934563/0.002133 | 0.960212/0.001257 | 0.947213/0.001264 | 0.939857/0.001484 |
| HistGradientBoostingClassifier | 0.990555 | 0.000350 | 0.988214 | 0.000479 | 0.932793/0.002565 | 0.959637/0.001860 | 0.946021/0.001338 | 0.938460/0.001574 |

## Selection

- Selected model: `RandomForestClassifier`
- Rationale: Best mean AP was 0.990555. Models within 0.002 were: RandomForestClassifier, HistGradientBoostingClassifier. The simplest eligible model is RandomForestClassifier.
- Rule: rank by mean average precision (AP/PR-AUC); if a simpler model is within 0.002 of the best mean AP, select it by simplicity order: Dummy, Decision Tree, Random Forest, HistGradientBoosting.

## Reproducibility

- Python: 3.12.10
- pandas: 3.1.2
- NumPy: 2.5.5
- scikit-learn: 1.9.1
- joblib: 1.6.0
- matplotlib: 3.11.2
- Random seed: 42
- The official test set was not used during training, model selection, or threshold selection.
