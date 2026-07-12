# Cyber Threat Detection with Machine Learning (UNSW-NB15)

A machine learning pipeline that classifies network traffic as normal or malicious
using the [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) intrusion
detection dataset.

## Overview

This project builds an end-to-end pipeline — from raw network traffic data to a trained,
evaluated classifier:

1. **Clean** the raw training/testing sets (`data-cleant.py`)
2. **Engineer features** specific to network traffic behavior (`feature-engineer.py`)
3. **Train** a Random Forest classifier (`train-model.py`)
4. **Evaluate** the model and generate a metrics report (`metrics.py`)

Supporting scripts (`verify.py`, `quick-col.py`, `file-checker.py`) were used during
development to validate data integrity, encodings, and column structure before training.

## Results

- **Model**: Random Forest Classifier (100 trees, scikit-learn)
- **Accuracy**: 95.19%
- **Test set size**: 51,535 samples

| Class          | Precision | Recall | F1-score |
|----------------|-----------|--------|----------|
| 0 (Normal)     | 0.93      | 0.94   | 0.93     |
| 1 (Attack)     | 0.96      | 0.96   | 0.96     |

Full report in [`final_model_metrics.txt`](final_model_metrics.txt).

## Feature Engineering

Beyond the raw traffic fields (packet counts, byte counts, duration, TTL, etc.), the
pipeline adds engineered features to help the model pick up on attack patterns:

- `proto_freq` / `is_rare_proto` — protocol frequency and rarity flag
- `service_freq` / `is_unknown_service` — service frequency and unknown-service flag
- `dur_log` / `is_long_conn` — log-scaled duration and long-connection flag
- `is_rejected` / `is_reset` — connection state flags (`REJ`, `RST`)

## Project Structure

```
.
├── data-cleant.py          # Combines + cleans the raw train/test sets
├── feature-engineer.py     # Adds engineered features, normalizes numeric columns
├── train-model.py          # Trains the Random Forest model, saves it + a feature
│                            # importance chart
├── metrics.py               # Re-evaluates the trained model and writes a metrics report
├── verify.py                # Sanity-checks that label columns exist in the raw data
├── quick-col.py             # Prints out the engineered dataset's column names
├── file-checker.py          # Confirms CSV files in /archive are readable and labeled
├── final_model_metrics.txt  # Saved evaluation report
├── rf_model_minimal_features.pkl  # Trained model
└── archive/                 # Raw + processed datasets (not included in this repo —
                              # see Data below)
```

## Data

The UNSW-NB15 dataset is not included in this repository due to file size. Download it
from the [official source](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and
place the training/testing CSVs in an `archive/` folder at the project root before
running the pipeline.

## Running the Pipeline

```bash
pip install -r requirements.txt

python data-cleant.py        # produces archive/UNSW_NB15_combined_cleaned.csv
python feature-engineer.py   # produces archive/UNSW_NB15_engineered_minimal.csv
python train-model.py        # trains + saves the model and feature importance chart
python metrics.py            # writes final_model_metrics.txt
```
