# Phase B Training Report

## Dataset

- Cleaned training rows: 100811
- Class 0: 51661
- Class 1 (attack): 49150
- SHA-256: `91e590e347be5ef9a61d70816bc6398d5502197a7db6892635600ec0ffbbfe33`
- Git commit: `db93123fdbd7f8fc93e5c0bfdc9801682e36f0d0`

## Cross-validation

- Split: StratifiedGroupKFold
- 5 folds, shuffled with random seed 42
- Stratified by binary `label` only
- Groups: SHA-256 hashes of canonical raw feature values excluding `id`, `label`, and `attack_cat`

| Fold | Train rows | Validation rows | Train 0/1 | Validation 0/1 | Shared groups |
|---|---|---|---|---|---|
| 1 | 80649 | 20162 | 41329/39320 | 10332/9830 | 0 |
| 2 | 80649 | 20162 | 41329/39320 | 10332/9830 | 0 |
| 3 | 80648 | 20163 | 41328/39320 | 10333/9830 | 0 |
| 4 | 80649 | 20162 | 41329/39320 | 10332/9830 | 0 |
| 5 | 80649 | 20162 | 41329/39320 | 10332/9830 | 0 |

| Model | Fold AP | Fold ROC-AUC | Fold Attack Precision | Fold Attack Recall | Fold Attack F1 | Fold Accuracy |
|---|---|---|---|---|---|---|
| DummyClassifier | 0.487551, 0.487551, 0.487527, 0.487551, 0.487551 | 0.500000, 0.500000, 0.500000, 0.500000, 0.500000 | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 | 0.000000, 0.000000, 0.000000, 0.000000, 0.000000 | 0.512449, 0.512449, 0.512473, 0.512449, 0.512449 |
| DecisionTreeClassifier | 0.971719, 0.970160, 0.971622, 0.969912, 0.970551 | 0.978898, 0.978473, 0.978175, 0.978273, 0.978819 | 0.886068, 0.892263, 0.903716, 0.895124, 0.884032 | 0.954934, 0.944456, 0.925229, 0.941200, 0.960834 | 0.919213, 0.917618, 0.914346, 0.917584, 0.920835 | 0.918163, 0.917320, 0.915489, 0.917568, 0.919452 |
| RandomForestClassifier | 0.983614, 0.984416, 0.984764, 0.983323, 0.984462 | 0.985630, 0.986185, 0.986510, 0.985288, 0.986442 | 0.914862, 0.915866, 0.917935, 0.911707, 0.916063 | 0.945575, 0.950153, 0.951272, 0.950661, 0.951475 | 0.929965, 0.932694, 0.934306, 0.930777, 0.933433 | 0.930562, 0.933142, 0.934782, 0.931058, 0.933836 |
| HistGradientBoostingClassifier | 0.983258, 0.983760, 0.984541, 0.983489, 0.984763 | 0.985061, 0.985375, 0.985992, 0.984765, 0.986072 | 0.913578, 0.915287, 0.916307, 0.910812, 0.916765 | 0.945270, 0.950763, 0.951170, 0.944354, 0.951272 | 0.929154, 0.932688, 0.933413, 0.927280, 0.933699 | 0.929719, 0.933092, 0.933839, 0.927785, 0.934134 |

## Mean and standard deviation
| Model | AP mean | AP std | ROC-AUC mean | ROC-AUC std | Attack Precision mean/std | Attack Recall mean/std | Attack F1 mean/std | Accuracy mean/std |
|---|---|---|---|---|---|---|---|
| DummyClassifier | 0.487546 | 0.000010 | 0.500000 | 0.000000 | 0.000000/0.000000 | 0.000000/0.000000 | 0.000000/0.000000 | 0.512454/0.000010 |
| DecisionTreeClassifier | 0.970793 | 0.000746 | 0.978528 | 0.000288 | 0.892241/0.007007 | 0.945331/0.012284 | 0.917919/0.002151 | 0.917598/0.001287 |
| RandomForestClassifier | 0.984116 | 0.000549 | 0.986011 | 0.000476 | 0.915287/0.002047 | 0.949827/0.002177 | 0.932235/0.001626 | 0.932676/0.001617 |
| HistGradientBoostingClassifier | 0.983962 | 0.000589 | 0.985453 | 0.000511 | 0.914550/0.002166 | 0.948566/0.003083 | 0.931247/0.002565 | 0.931714/0.002517 |

## Selection

- Selected model: `RandomForestClassifier`
- Rationale: Best mean AP was 0.984116. Models within 0.002 were: RandomForestClassifier, HistGradientBoostingClassifier. The simplest eligible model is RandomForestClassifier.
- Rule: rank by mean average precision (AP/PR-AUC); if a simpler model is within 0.002 of the best mean AP, select it by simplicity order: Dummy, Decision Tree, Random Forest, HistGradientBoosting.

## Reproducibility

- Python: 3.12.10
- pandas: 3.1.2
- NumPy: 2.5.5
- scikit-learn: 1.9.1
- joblib: 1.6.0
- matplotlib: 3.11.2
- Random seed: 42
- Official test set was not used during training or model/threshold selection.
