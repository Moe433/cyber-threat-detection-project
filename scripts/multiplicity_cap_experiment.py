from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml_pipeline import build_feature_groups
from preprocessor import Preprocessor


SEED = 42
OUTER_SPLITS = 5
INNER_SPLITS = 5
CAP = 5
RECALL_FLOORS = (0.95, 0.90)

BASELINE_PATH = ROOT / "archive" / "UNSW_NB15_train_cleaned.csv"
ORIGINAL_PATH = ROOT / "archive" / "UNSW_NB15_training-set.csv"
OUTPUT_DIR = ROOT / "reports" / "multiplicity_cap_experiment"

PROTECTED_PATHS = [
    ROOT / "artifacts" / "phase_b_pipeline.joblib",
    ROOT / "reports" / "test_metrics.json",
    ROOT / "reports" / "test_report.md",
    ROOT / "reports" / "confusion_matrix.png",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"id", "label", "attack_cat"}
    return [
        str(column)
        for column in df.columns
        if str(column).strip().lower() not in excluded
    ]


def conflict_clean_original() -> pd.DataFrame:
    df = pd.read_csv(ORIGINAL_PATH)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["label"]).copy()
    columns = feature_columns(df)

    label_counts = df.groupby(columns, dropna=False)["label"].nunique()
    conflicting = label_counts[label_counts > 1]
    if conflicting.empty:
        return df

    conflict_keys = set(
        tuple(values)
        for values in conflicting.reset_index()[columns].itertuples(
            index=False,
            name=None,
        )
    )
    row_keys = df[columns].fillna("__MISS__").apply(tuple, axis=1)
    keep = row_keys.map(lambda key: key not in conflict_keys)
    return df.loc[keep].copy()


def cap_multiplicity(df: pd.DataFrame, cap: int) -> pd.DataFrame:
    columns = feature_columns(df)
    capped = []
    for _, group in df.groupby(columns, dropna=False, sort=False):
        capped.append(group.iloc[:cap].copy())
    return pd.concat(capped, ignore_index=True)


def dataset_statistics(
    name: str,
    df: pd.DataFrame,
) -> dict[str, object]:
    columns = feature_columns(df)
    group_sizes = df.groupby(columns, dropna=False).size()
    repeated = group_sizes[group_sizes > 1]
    extra = int((group_sizes - 1).clip(lower=0).sum())

    class_counts = df["label"].value_counts().sort_index()
    return {
        "candidate": name,
        "rows": int(len(df)),
        "class_0": int(class_counts.get(0, 0)),
        "class_1": int(class_counts.get(1, 0)),
        "class_0_pct": float((df["label"] == 0).mean()),
        "class_1_pct": float((df["label"] == 1).mean()),
        "unique_feature_groups": int(len(group_sizes)),
        "repeated_feature_groups": int(len(repeated)),
        "extra_duplicate_rows": extra,
        "maximum_group_multiplicity": int(group_sizes.max()),
        "largest_group_multiplicity_values": [
            int(value) for value in group_sizes.nlargest(10).tolist()
        ],
    }


def random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=100,
        random_state=SEED,
        n_jobs=-1,
    )


def inner_outer_oof(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]], float]:
    labels = df["label"].to_numpy(dtype=int)
    groups = build_feature_groups(df)
    outer_splitter = StratifiedGroupKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    oof_probabilities = np.full(len(df), np.nan, dtype=float)
    oof_counts = np.zeros(len(df), dtype=int)
    outer_records: list[dict[str, object]] = []
    nested_started = time.perf_counter()

    for outer_fold, (outer_train_idx, outer_validation_idx) in enumerate(
        outer_splitter.split(df, labels, groups),
        start=1,
    ):
        outer_train_groups = set(groups.iloc[outer_train_idx].tolist())
        outer_validation_groups = set(
            groups.iloc[outer_validation_idx].tolist()
        )
        shared = len(
            outer_train_groups.intersection(outer_validation_groups)
        )
        if shared != 0:
            raise RuntimeError(
                f"Outer fold {outer_fold} has {shared} shared feature groups"
            )

        outer_train = df.iloc[outer_train_idx].copy()
        outer_validation = df.iloc[outer_validation_idx].copy()
        inner_labels = outer_train["label"].to_numpy(dtype=int)
        inner_groups = build_feature_groups(outer_train)
        inner_splitter = StratifiedGroupKFold(
            n_splits=INNER_SPLITS,
            shuffle=True,
            random_state=SEED,
        )

        inner_probabilities = np.full(len(outer_train), np.nan, dtype=float)
        inner_counts = np.zeros(len(outer_train), dtype=int)

        for inner_train_idx, inner_validation_idx in inner_splitter.split(
            outer_train,
            inner_labels,
            inner_groups,
        ):
            inner_train_groups = set(
                inner_groups.iloc[inner_train_idx].tolist()
            )
            inner_validation_groups = set(
                inner_groups.iloc[inner_validation_idx].tolist()
            )
            inner_shared = len(
                inner_train_groups.intersection(inner_validation_groups)
            )
            if inner_shared != 0:
                raise RuntimeError(
                    "Inner fold has shared feature groups"
                )

            inner_train = outer_train.iloc[inner_train_idx].copy()
            inner_validation = outer_train.iloc[inner_validation_idx].copy()
            preprocessor = Preprocessor()
            preprocessor.fit(inner_train)
            inner_train_features = preprocessor.transform(inner_train)
            inner_validation_features = preprocessor.transform(
                inner_validation
            )
            model = clone(random_forest())
            model.fit(
                inner_train_features,
                inner_train["label"].to_numpy(dtype=int),
            )
            inner_validation_probabilities = model.predict_proba(
                inner_validation_features
            )
            positive_index = list(model.classes_).index(1)
            inner_probabilities[inner_validation_idx] = (
                inner_validation_probabilities[:, positive_index]
            )
            inner_counts[inner_validation_idx] += 1

        if not np.isfinite(inner_probabilities).all():
            raise RuntimeError(
                f"Outer fold {outer_fold} did not receive complete inner OOF predictions"
            )
        if not np.array_equal(
            inner_counts,
            np.ones(len(outer_train), dtype=int),
        ):
            raise RuntimeError(
                f"Outer fold {outer_fold} inner OOF counts were not exactly one"
            )

        selected_thresholds: dict[float, float] = {}
        for recall_floor in RECALL_FLOORS:
            threshold = threshold_for_recall_floor(
                inner_labels,
                inner_probabilities,
                recall_floor,
            )
            selected_thresholds[recall_floor] = threshold

        outer_preprocessor = Preprocessor()
        outer_preprocessor.fit(outer_train)
        outer_train_features = outer_preprocessor.transform(outer_train)
        outer_validation_features = outer_preprocessor.transform(
            outer_validation
        )
        outer_model = clone(random_forest())
        outer_model.fit(
            outer_train_features,
            outer_train["label"].to_numpy(dtype=int),
        )
        outer_probabilities = outer_model.predict_proba(
            outer_validation_features
        )
        positive_index = list(outer_model.classes_).index(1)
        outer_validation_probabilities = outer_probabilities[
            :, positive_index
        ]

        oof_probabilities[outer_validation_idx] = (
            outer_validation_probabilities
        )
        oof_counts[outer_validation_idx] += 1

        fold_result = {
            "outer_fold": outer_fold,
            "train_rows": int(len(outer_train)),
            "validation_rows": int(len(outer_validation)),
            "shared_feature_groups": shared,
            "thresholds": {},
        }

        for recall_floor in RECALL_FLOORS:
            threshold = selected_thresholds[recall_floor]
            metrics = operating_metrics(
                outer_validation["label"].to_numpy(dtype=int),
                outer_validation_probabilities,
                threshold,
            )
            fold_result["thresholds"][f"{recall_floor:.2f}"] = {
                "selected_threshold": threshold,
                **metrics,
            }

        fold_result["threshold_0_50"] = operating_metrics(
            outer_validation["label"].to_numpy(dtype=int),
            outer_validation_probabilities,
            0.5,
        )
        outer_records.append(fold_result)

    if not np.isfinite(oof_probabilities).all():
        raise RuntimeError("Not every outer validation row received an OOF prediction")
    if not np.array_equal(
        oof_counts,
        np.ones(len(df), dtype=int),
    ):
        raise RuntimeError("Not every outer validation row received exactly one OOF prediction")

    runtime_seconds = time.perf_counter() - nested_started
    return (
        oof_probabilities,
        labels,
        outer_records,
        runtime_seconds,
    )


def threshold_for_recall_floor(
    labels: np.ndarray,
    probabilities: np.ndarray,
    recall_floor: float,
) -> float:
    order = np.argsort(-probabilities, kind="stable")
    sorted_probabilities = probabilities[order]
    sorted_labels = labels[order]
    total_positives = int((sorted_labels == 1).sum())
    total_negatives = int((sorted_labels == 0).sum())

    if total_positives == 0 or total_negatives == 0:
        raise RuntimeError(
            "Inner threshold selection requires both classes"
        )

    cumulative_positives = np.cumsum(sorted_labels == 1)
    cumulative_negatives = np.cumsum(sorted_labels == 0)
    unique_positions = np.flatnonzero(
        np.r_[True, sorted_probabilities[1:] != sorted_probabilities[:-1]]
    )

    candidates = []
    for position in unique_positions:
        recall = cumulative_positives[position] / total_positives
        fpr = cumulative_negatives[position] / total_negatives
        if recall >= recall_floor:
            candidates.append(
                (
                    fpr,
                    -recall,
                    -float(sorted_probabilities[position]),
                    float(sorted_probabilities[position]),
                )
            )

    if not candidates:
        raise RuntimeError(
            f"No inner threshold reaches recall floor {recall_floor}"
        )
    candidates.sort()
    return float(candidates[0][-1])


def operating_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "fpr": float(fp / (fp + tn) if (fp + tn) else 0.0),
        "fnr": float(fn / (fn + tp) if (fn + tp) else 0.0),
        "precision": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "f1": float(
            f1_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "accuracy": float((predictions == labels).mean()),
    }


def summarize_outer_folds(
    outer_records: list[dict[str, object]],
    target_key: str,
) -> dict[str, object]:
    rows = []
    pooled_tn = pooled_fp = pooled_fn = pooled_tp = 0

    for outer_record in outer_records:
        metrics = (
            outer_record[target_key]
            if target_key == "threshold_0_50"
            else outer_record["thresholds"][target_key]
        )
        rows.append({"outer_fold": outer_record["outer_fold"], **metrics})
        pooled_tn += int(metrics["tn"])
        pooled_fp += int(metrics["fp"])
        pooled_fn += int(metrics["fn"])
        pooled_tp += int(metrics["tp"])

    pooled_fpr = pooled_fp / (pooled_fp + pooled_tn)
    pooled_fnr = pooled_fn / (pooled_fn + pooled_tp)
    pooled_precision = (
        pooled_tp / (pooled_tp + pooled_fp)
        if (pooled_tp + pooled_fp)
        else 0.0
    )
    pooled_recall = (
        pooled_tp / (pooled_tp + pooled_fn)
        if (pooled_tp + pooled_fn)
        else 0.0
    )
    pooled_f1 = (
        2 * pooled_precision * pooled_recall
        / (pooled_precision + pooled_recall)
        if (pooled_precision + pooled_recall)
        else 0.0
    )

    result = {
        "fold_values": rows,
        "fold_mean": {},
        "fold_std": {},
        "pooled_confusion": {
            "tn": pooled_tn,
            "fp": pooled_fp,
            "fn": pooled_fn,
            "tp": pooled_tp,
        },
        "pooled": {
            "fpr": pooled_fpr,
            "fnr": pooled_fnr,
            "precision": pooled_precision,
            "recall": pooled_recall,
            "f1": pooled_f1,
        },
    }
    for metric in ("fpr", "fnr", "precision", "recall", "f1", "accuracy"):
        values = np.asarray([row[metric] for row in rows], dtype=float)
        result["fold_mean"][metric] = float(values.mean())
        result["fold_std"][metric] = float(values.std(ddof=0))
    if target_key != "threshold_0_50":
        threshold_values = np.asarray(
            [
                row["selected_threshold"]
                for row in rows
            ],
            dtype=float,
        )
        result["fold_mean"]["selected_threshold"] = float(
            threshold_values.mean()
        )
        result["fold_std"]["selected_threshold"] = float(
            threshold_values.std(ddof=0)
        )
    return result


def subgroup_fpr(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    threshold_values: np.ndarray,
    threshold_label: str,
) -> list[dict[str, object]]:
    labels = df["label"].to_numpy(dtype=int)
    predictions = (probabilities >= threshold_values).astype(int)
    normal_mask = labels == 0
    rows: list[dict[str, object]] = []

    for column in ("state", "service", "proto"):
        if column not in df.columns:
            continue
        temp = pd.DataFrame(
            {
                "value": df.loc[normal_mask, column].fillna("__MISS__").astype(str),
                "prediction": predictions[normal_mask],
            }
        )
        for value, group in temp.groupby("value", sort=True):
            normal_count = len(group)
            if normal_count >= 20:
                false_positives = int((group["prediction"] == 1).sum())
                rows.append(
                    {
                        "threshold": threshold_label,
                        "group_type": column,
                        "group": str(value),
                        "normal_rows": normal_count,
                        "false_positives": false_positives,
                        "fpr": float(false_positives / normal_count),
                    }
                )

    if "dur" in df.columns:
        dur = df.loc[normal_mask, "dur"]
        prediction = predictions[normal_mask]
        buckets = pd.cut(
            dur,
            bins=[-np.inf, 0.0, 1.0, 10.0, 60.0, np.inf],
            labels=["<=0", "(0,1]", "(1,10]", "(10,60]", ">60"],
        )
        temp = pd.DataFrame({"bucket": buckets, "prediction": prediction})
        for value, group in temp.groupby("bucket", observed=True):
            normal_count = len(group)
            false_positives = int((group["prediction"] == 1).sum())
            rows.append(
                {
                    "threshold": threshold_label,
                    "group_type": "dur_range",
                    "group": str(value),
                    "normal_rows": normal_count,
                    "false_positives": false_positives,
                    "fpr": float(false_positives / normal_count),
                }
            )

    for column in ("sttl", "dttl", "ct_state_ttl"):
        if column not in df.columns:
            continue
        normal_values = df.loc[normal_mask, column]
        prediction = predictions[normal_mask]
        try:
            buckets = pd.qcut(normal_values, q=4, duplicates="drop")
        except Exception:
            buckets = pd.cut(normal_values, bins=4)
        temp = pd.DataFrame({"bucket": buckets, "prediction": prediction})
        for value, group in temp.groupby("bucket", observed=True):
            normal_count = len(group)
            false_positives = int((group["prediction"] == 1).sum())
            rows.append(
                {
                    "threshold": threshold_label,
                    "group_type": f"ttl_quartile:{column}",
                    "group": str(value),
                    "normal_rows": normal_count,
                    "false_positives": false_positives,
                    "fpr": float(false_positives / normal_count),
                }
            )

    return sorted(
        rows,
        key=lambda row: (
            -row["fpr"],
            row["group_type"],
            row["normal_rows"],
        ),
    )


def build_outer_threshold_array(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    outer_records: list[dict[str, object]],
    target_key: str,
) -> np.ndarray:
    groups = build_feature_groups(df)
    labels = df["label"].to_numpy(dtype=int)
    splitter = StratifiedGroupKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=SEED,
    )
    threshold_values = np.zeros(len(df), dtype=float)

    for fold_number, (_, outer_validation_idx) in enumerate(
        splitter.split(df, labels, groups),
        start=1,
    ):
        record = outer_records[fold_number - 1]
        if target_key == "threshold_0_50":
            threshold = 0.5
        else:
            threshold = float(
                record["thresholds"][target_key]["selected_threshold"]
            )
        threshold_values[outer_validation_idx] = threshold
    return threshold_values


def write_report(
    output_dir: Path,
    candidate_results: dict[str, object],
    runtime_seconds: float,
) -> None:
    lines = [
        "# Multiplicity-Cap Training Experiment",
        "",
        "## Scope",
        "",
        "- Training data only.",
        "- The official test CSV was not opened or used.",
        "- Existing model bundle and official evaluation reports were not modified.",
        "- No production module was changed.",
        "- Cap C: 5 observations per identical raw-feature group.",
        "",
        "## Controls",
        "",
        "- RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)",
        "- 5 outer grouped folds; 5 inner grouped folds inside each outer training partition",
        "- StratifiedGroupKFold(5, shuffle=True, random_state=42)",
        "- Inner predictions select thresholds for at least 95% and 90% attack recall.",
        "- Selected thresholds are applied only to the untouched outer validation fold.",
        "- Feature groups hash canonical raw values excluding id, label, and attack_cat.",
        "- Every candidate uses a fresh fitted Preprocessor per fit partition.",
        "",
        "## Dataset treatment",
        "",
        "| Candidate | Rows | Normal | Attack | Unique groups | Repeated groups | Extra duplicate rows | Maximum multiplicity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for candidate_name, result in candidate_results.items():
        stats = result["dataset_statistics"]
        lines.append(
            f"| {candidate_name} "
            f"| {stats['rows']} "
            f"| {stats['class_0']} "
            f"| {stats['class_1']} "
            f"| {stats['unique_feature_groups']} "
            f"| {stats['repeated_feature_groups']} "
            f"| {stats['extra_duplicate_rows']} "
            f"| {stats['maximum_group_multiplicity']} |"
        )

    lines.extend(
        [
            "",
            "## OOF ranking",
            "",
            "| Candidate | AP | ROC-AUC | Runtime seconds |",
            "|---|---:|---:|---:|",
        ]
    )
    for candidate_name, result in candidate_results.items():
        lines.append(
            f"| {candidate_name} "
            f"| {result['oof_ap']:.6f} "
            f"| {result['oof_roc_auc']:.6f} "
            f"| {result['runtime_seconds']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Nested outer-fold results",
            "",
        ]
    )
    for candidate_name, result in candidate_results.items():
        lines.append(f"### {candidate_name}")
        lines.append("")
        for target_label in ("0.95", "0.90"):
            summary = result["nested_summary"][target_label]
            pooled = summary["pooled"]
            lines.append(
                f"#### Recall floor {target_label}"
            )
            lines.append("")
            lines.append(
                "| Fold | Threshold | FPR | Recall | Precision | F1 |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|")
            for fold_value, outer_record in zip(
                summary["fold_values"],
                result["outer_records"],
            ):
                lines.append(
                    f"| {outer_record['outer_fold']} "
                    f"| {fold_value['selected_threshold']:.6f} "
                    f"| {fold_value['fpr']:.6f} "
                    f"| {fold_value['recall']:.6f} "
                    f"| {fold_value['precision']:.6f} "
                    f"| {fold_value['f1']:.6f} |"
                )
            lines.append("")
            lines.append(
                f"- Fold mean: FPR={summary['fold_mean']['fpr']:.6f}, "
                f"recall={summary['fold_mean']['recall']:.6f}, "
                f"precision={summary['fold_mean']['precision']:.6f}, "
                f"F1={summary['fold_mean']['f1']:.6f}"
            )
            lines.append(
                f"- Fold std: FPR={summary['fold_std']['fpr']:.6f}, "
                f"recall={summary['fold_std']['recall']:.6f}, "
                f"precision={summary['fold_std']['precision']:.6f}, "
                f"F1={summary['fold_std']['f1']:.6f}"
            )
            lines.append(
                f"- Pooled: TN={summary['pooled_confusion']['tn']}, "
                f"FP={summary['pooled_confusion']['fp']}, "
                f"FN={summary['pooled_confusion']['fn']}, "
                f"TP={summary['pooled_confusion']['tp']}, "
                f"FPR={pooled['fpr']:.6f}, "
                f"recall={pooled['recall']:.6f}, "
                f"precision={pooled['precision']:.6f}, "
                f"F1={pooled['f1']:.6f}"
            )
            lines.append("")

    lines.extend(
        [
            "## Subgroup FPR",
            "",
            "Subgroup FPR values are included in `subgroup_fpr.csv`.",
            "At threshold 0.50 and at the nested 95%/90% target operating points.",
            "",
            "## Interpretation",
            "",
            "- Results are based only on training-fold OOF and nested outer-fold predictions.",
            "- A candidate is not production-ready merely because it improves training-only OOF AP.",
            "- Nested thresholds are independently selected for each outer training partition.",
            "- Pooled and fold results should be interpreted together.",
            "- No official-test labels, bundle, threshold, or reports were used or modified.",
            "",
            "## Runtime",
            "",
            f"- Total elapsed seconds: {runtime_seconds:.1f}",
            f"- Python: {platform.python_version()}",
            f"- pandas: {pd.__version__}",
            f"- NumPy: {np.__version__}",
            f"- scikit-learn: {__import__('sklearn').__version__}",
            "",
        ]
    )
    (output_dir / "experiment_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> int:
    if not BASELINE_PATH.is_file():
        raise FileNotFoundError(f"Missing baseline: {BASELINE_PATH}")
    if not ORIGINAL_PATH.is_file():
        raise FileNotFoundError(f"Missing original training CSV: {ORIGINAL_PATH}")

    protected_before = {
        path.name: sha256_file(path) if path.is_file() else "MISSING"
        for path in PROTECTED_PATHS
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(BASELINE_PATH)
    baseline.columns = baseline.columns.str.strip()
    multiplicity_b = conflict_clean_original()
    multiplicity_c = cap_multiplicity(multiplicity_b, CAP)

    candidate_frames = {
        "A_current_cleaned": baseline,
        "B_full_multiplicity": multiplicity_b,
        "C_capped_multiplicity_5": multiplicity_c,
    }

    candidate_results: dict[str, object] = {}
    subgroup_rows: list[dict[str, object]] = []
    outer_row_results: list[dict[str, object]] = []

    overall_started = time.perf_counter()
    for candidate_name, df in candidate_frames.items():
        candidate_started = time.perf_counter()
        labels = df["label"].to_numpy(dtype=int)
        if set(labels.tolist()) != {0, 1}:
            raise RuntimeError(
                f"{candidate_name} does not contain both binary labels"
            )

        oof_probabilities, oof_labels, outer_records, nested_runtime = (
            inner_outer_oof(df)
        )
        oof_ap = float(
            average_precision_score(oof_labels, oof_probabilities)
        )
        oof_roc_auc = float(
            roc_auc_score(oof_labels, oof_probabilities)
        )

        for outer_record in outer_records:
            outer_row_results.append(
                {
                    "candidate": candidate_name,
                    **outer_record,
                }
            )

        nested_summary = {
            "0.95": summarize_outer_folds(
                outer_records,
                "0.95",
            ),
            "0.90": summarize_outer_folds(
                outer_records,
                "0.90",
            ),
            "0.50": summarize_outer_folds(
                outer_records,
                "threshold_0_50",
            ),
        }

        threshold_050 = np.full(len(df), 0.5, dtype=float)
        subgroup_rows.extend(
            {
                "candidate": candidate_name,
                **row,
            }
            for row in subgroup_fpr(
                df,
                oof_probabilities,
                threshold_050,
                "0.50",
            )
        )

        for target_label in ("0.95", "0.90"):
            threshold_values = build_outer_threshold_array(
                df,
                oof_probabilities,
                outer_records,
                target_label,
            )
            subgroup_rows.extend(
                {
                    "candidate": candidate_name,
                    **row,
                }
                for row in subgroup_fpr(
                    df,
                    oof_probabilities,
                    threshold_values,
                    target_label,
                )
            )

        candidate_results[candidate_name] = {
            "dataset_statistics": dataset_statistics(candidate_name, df),
            "oof_ap": oof_ap,
            "oof_roc_auc": oof_roc_auc,
            "runtime_seconds": nested_runtime,
            "nested_summary": nested_summary,
            "outer_records": outer_records,
        }
        print(
            f"{candidate_name}: AP={oof_ap:.6f} "
            f"ROC-AUC={oof_roc_auc:.6f} "
            f"runtime={time.perf_counter() - candidate_started:.1f}s"
        )

    total_runtime = time.perf_counter() - overall_started

    pd.DataFrame(subgroup_rows).to_csv(
        OUTPUT_DIR / "subgroup_fpr.csv",
        index=False,
    )
    pd.DataFrame(outer_row_results).to_csv(
        OUTPUT_DIR / "outer_fold_results.csv",
        index=False,
    )

    stats_rows = [
        result["dataset_statistics"]
        for result in candidate_results.values()
    ]
    pd.DataFrame(stats_rows).to_csv(
        OUTPUT_DIR / "dataset_statistics.csv",
        index=False,
    )

    serializable = {}
    for candidate_name, result in candidate_results.items():
        serializable[candidate_name] = {
            "dataset_statistics": result["dataset_statistics"],
            "oof_ap": result["oof_ap"],
            "oof_roc_auc": result["oof_roc_auc"],
            "runtime_seconds": result["runtime_seconds"],
            "nested_summary": result["nested_summary"],
            "outer_records": result["outer_records"],
        }
    (OUTPUT_DIR / "experiment_results.json").write_text(
        json.dumps(serializable, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    write_report(
        OUTPUT_DIR,
        candidate_results,
        total_runtime,
    )

    protected_after = {
        path.name: sha256_file(path) if path.is_file() else "MISSING"
        for path in PROTECTED_PATHS
    }
    if protected_before != protected_after:
        raise RuntimeError(
            "A protected model bundle or official evaluation artifact changed"
        )

    print(
        f"runtime_seconds={total_runtime:.1f}"
    )
    print(f"output_dir={OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
