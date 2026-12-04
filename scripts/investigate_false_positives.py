from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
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
N_SPLITS = 5
TRAINING_PATH = ROOT / "archive" / "UNSW_NB15_train_cleaned.csv"
OUTPUT_DIR = ROOT / "reports" / "false_positive_investigation"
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


def threshold_metrics(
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
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "f1": float(
            f1_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "false_positive_rate": float(fp / (fp + tn) if (fp + tn) else 0.0),
        "false_negative_rate": float(fn / (fn + tp) if (fn + tp) else 0.0),
    }


def pattern_rows(
    normal_df: pd.DataFrame,
    fp_mask: np.ndarray,
    column: str,
    analysis: str,
) -> list[dict[str, object]]:
    if column not in normal_df.columns:
        return []

    rows: list[dict[str, object]] = []
    grouped = normal_df.groupby(column, dropna=False, sort=True)
    for value, indices in grouped.groups.items():
        group_indices = normal_df.index.get_indexer(indices)
        group_mask = fp_mask[group_indices]
        normal_count = len(group_indices)
        fp_count = int(group_mask.sum())
        if normal_count:
            rows.append(
                {
                    "analysis": analysis,
                    "group": str(value),
                    "normal_rows": normal_count,
                    "false_positives": fp_count,
                    "false_positive_rate": fp_count / normal_count,
                }
            )
    return rows


def duration_rows(
    normal_df: pd.DataFrame,
    fp_mask: np.ndarray,
) -> list[dict[str, object]]:
    if "dur" not in normal_df.columns:
        return []

    bins = [-np.inf, 0.0, 1.0, 10.0, 60.0, np.inf]
    labels = ["<=0", "(0,1]", "(1,10]", "(10,60]", ">60"]
    bucket = pd.cut(normal_df["dur"], bins=bins, labels=labels)
    normal_df = normal_df.assign(_dur_bucket=bucket)
    fp_mask = pd.Series(fp_mask, index=normal_df.index)

    rows = []
    for value, group in normal_df.groupby("_dur_bucket", observed=True):
        normal_count = len(group)
        fp_count = int(fp_mask.loc[group.index].sum())
        rows.append(
            {
                "analysis": "dur_range",
                "group": str(value),
                "normal_rows": normal_count,
                "false_positives": fp_count,
                "false_positive_rate": fp_count / normal_count if normal_count else 0.0,
            }
        )
    return rows


def write_report(
    training_df: pd.DataFrame,
    threshold_rows: list[dict[str, object]],
    pattern_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    oof_labels: np.ndarray,
    oof_probabilities: np.ndarray,
    fold_shared_groups: list[int],
    protected_hashes: dict[str, str],
    training_hash: str,
) -> None:
    roc_auc = float(roc_auc_score(oof_labels, oof_probabilities))
    average_precision = float(
        average_precision_score(oof_labels, oof_probabilities)
    )
    threshold_rows_for_report = [
        row for row in threshold_rows
        if row.get("threshold_source") == "fixed_grid"
    ]

    fixed_0_5 = next(
        row for row in threshold_rows_for_report if row["threshold"] == 0.5
    )
    max_f1_row = max(threshold_rows_for_report, key=lambda row: float(row["f1"]))

    normal_count = int((oof_labels == 0).sum())
    fp_count = int(fixed_0_5["fp"])
    attack_count = int((oof_labels == 1).sum())

    top_patterns = pattern_df.sort_values(
        ["false_positive_rate", "false_positives"],
        ascending=[False, False],
    ).head(15)
    top_features = importance_df.sort_values(
        "importance_mean",
        ascending=False,
    ).head(15)

    lines = [
        "# False-Positive Investigation",
        "",
        "## Scope and data",
        "",
        "- Dataset: cleaned training CSV only.",
        "- Official UNSW-NB15 test CSV: not loaded or inspected.",
        "- Existing model bundle and official-test reports: read only for SHA-256 verification; none were modified.",
        f"- Training rows: {len(training_df)}",
        f"- Training SHA-256: `{training_hash}`",
        f"- Binary class distribution: 0={normal_count}, 1={attack_count}",
        f"- Git commit: `{git_commit_hash() or 'unavailable'}`",
        "",
        "## Fold and preprocessing configuration",
        "",
        "- StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "- Stratification: binary `label` only",
        "- Groups: SHA-256 of canonical raw feature values excluding `id`, `label`, and `attack_cat`",
        "- Every fold creates a fresh `Preprocessor()` fitted only on that fold's training partition.",
        "- Every fold creates a fresh cloned `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`.",
        "- `attack_cat` was not used as a feature, group, or stratification input.",
        f"- Shared feature groups in folds: {fold_shared_groups}",
        "- Every training row received exactly one out-of-fold probability.",
        "",
        "## Overall out-of-fold ranking",
        "",
        f"- ROC-AUC: {roc_auc:.6f}",
        f"- Average precision / PR-AUC: {average_precision:.6f}",
        "",
        "## Threshold comparison",
        "",
        "| Threshold | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | FPR | FNR |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in threshold_rows_for_report:
        lines.append(
            f"| {float(row['threshold']):.2f} "
            f"| {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} "
            f"| {float(row['accuracy']):.6f} "
            f"| {float(row['precision']):.6f} "
            f"| {float(row['recall']):.6f} "
            f"| {float(row['f1']):.6f} "
            f"| {float(row['false_positive_rate']):.6f} "
            f"| {float(row['false_negative_rate']):.6f} |"
        )

    lines.extend(
        [
            "",
            "### Validation-only threshold candidates",
            "",
            f"- Highest-F1 validation threshold: {float(max_f1_row['threshold']):.2f}",
            f"- Highest-F1 validation metrics: F1={float(max_f1_row['f1']):.6f}, "
            f"FPR={float(max_f1_row['false_positive_rate']):.6f}, "
            f"recall={float(max_f1_row['recall']):.6f}",
            "- This threshold is reported as a validation-only metric candidate, not a production recommendation.",
            "- The maximum-F1 threshold is not selected automatically for operations because it gives equal binary-counting priority to precision and recall; it does not encode the cost of missed attacks.",
            "",
            "## Main false-positive findings",
            "",
            f"- At threshold 0.50, normal rows={normal_count}, false positives={fp_count}, FPR={float(fixed_0_5['false_positive_rate']):.6f}.",
            "",
            "| Analysis | Group | Normal rows | False positives | FPR |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for _, row in top_patterns.iterrows():
        lines.append(
            f"| {row['analysis']} | {row['group']} | {int(row['normal_rows'])} "
            f"| {int(row['false_positives'])} "
            f"| {float(row['false_positive_rate']):.6f} |"
        )

    lines.extend(
        [
            "",
            "## Feature-importance diagnostics",
            "",
            "| Feature | Mean importance | Std |",
            "|---|---:|---:|",
        ]
    )
    for _, row in top_features.iterrows():
        lines.append(
            f"| {row['feature']} | {float(row['importance_mean']):.6f} "
            f"| {float(row['importance_std']):.6f} |"
        )

    constant_features = []
    full_preprocessor = Preprocessor()
    full_preprocessor.fit(training_df)
    transformed_training = full_preprocessor.transform(training_df)
    for column in transformed_training.columns:
        if transformed_training[column].nunique(dropna=False) <= 1:
            constant_features.append(column)

    lines.extend(
        [
            "",
            "### Constant or low-information features",
            "",
            "- Raw or engineered features with only one distinct value in the cleaned training dataset:",
            f"{', '.join(f'`{name}`' for name in constant_features) if constant_features else 'None'}",
            "- Constant features have no fold-level predictive power unless a transform or future data state causes them to change.",
            "",
            "## Interpretation",
            "",
            "### Measured",
            "",
            "- The findings above are measured from out-of-fold probabilities and labels.",
            "- Any feature-pattern rates describe associations in this cleaned training validation data.",
            "- They do not establish a causal reason for false positives.",
            "",
            "### Hypotheses",
            "",
            "- False positives may be concentrated in normal traffic whose raw features overlap attack traffic.",
            "- Protocol, service, state, or duration effects may reflect repeated traffic patterns rather than causal behavior.",
            "- High-importance features may be proxying data acquisition patterns or network-address-like counts.",
            "- Class overlap and dataset artifact structure may limit the model's ability to separate normal traffic.",
            "",
            "### Operational trade-off",
            "",
            "- Raising the threshold generally reduces attack alerts and false positives but increases missed attacks.",
            "- Lowering the threshold usually catches more attacks but sends more normal traffic to alerts.",
            "- False negatives can enable undetected intrusion, while false alarms add analyst cost and may cause alert fatigue.",
            "- The threshold should therefore be chosen against an explicitly defined operational false-negative budget, not by validation F1 alone.",
            "",
            "## Suitability assessment",
            "",
            "This pipeline appears suitable for a technical intrusion-detection demonstration because it has strong out-of-fold ranking and fold isolation.",
            "It should not be considered operationally ready without a defined alert budget, deployment context, threshold policy, and independent real-world validation.",
            "",
            "## Recommended next steps",
            "",
            "- Add a cost-sensitive threshold policy based on estimated analyst cost and missed-attack cost.",
            "- Continue false-positive review by protocol, service, state, duration, and repeated feature patterns.",
            "- Use time-aware or deployment-representative validation where available.",
            "- Test calibration quality and probability reliability.",
            "- Consider further model families only after preserving the same grouped validation and preprocessing isolation.",
            "",
            "## Protected artifact verification",
            "",
        ]
    )
    for path, digest in protected_hashes.items():
        lines.append(f"- `{path}`: `{digest}`")

    lines.extend(
        [
            "",
            "## Environment",
            "",
            f"- Python: {platform.python_version()}",
            f"- pandas: {pd.__version__}",
            f"- NumPy: {np.__version__}",
            f"- scikit-learn: {__import__('sklearn').__version__}",
            f"- matplotlib: {matplotlib.__version__}",
            "",
        ]
    )
    (OUTPUT_DIR / "investigation_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    if not TRAINING_PATH.is_file():
        raise FileNotFoundError(f"Missing cleaned training CSV: {TRAINING_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    protected_hashes = {}
    for path in PROTECTED_PATHS:
        protected_hashes[path.name] = sha256_file(path) if path.is_file() else "MISSING"

    protected_before = dict(protected_hashes)
    training_df = pd.read_csv(TRAINING_PATH)
    training_df.columns = training_df.columns.str.strip()
    if "label" not in training_df.columns:
        raise ValueError("Training data is missing label")
    if not training_df["label"].isin([0, 1]).all():
        raise ValueError("Training labels must contain only 0 and 1")

    groups = build_feature_groups(training_df)
    labels = training_df["label"].to_numpy(dtype=int)
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    oof_probabilities = np.full(len(training_df), np.nan, dtype=float)
    oof_counts = np.zeros(len(training_df), dtype=int)
    fold_shared_groups: list[int] = []
    importance_rows: list[pd.DataFrame] = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(training_df, labels, groups),
        start=1,
    ):
        train_groups = set(groups.iloc[train_indices].tolist())
        validation_groups = set(groups.iloc[validation_indices].tolist())
        shared = len(train_groups.intersection(validation_groups))
        fold_shared_groups.append(shared)
        if shared:
            raise RuntimeError(
                f"Fold {fold_number} has {shared} shared feature groups"
            )

        fold_train = training_df.iloc[train_indices].copy()
        fold_validation = training_df.iloc[validation_indices].copy()

        preprocessor = Preprocessor()
        preprocessor.fit(fold_train)
        train_features = preprocessor.transform(fold_train)
        validation_features = preprocessor.transform(fold_validation)

        model = clone(
            RandomForestClassifier(
                n_estimators=100,
                random_state=SEED,
                n_jobs=-1,
            )
        )
        model.fit(
            train_features,
            fold_train["label"].to_numpy(dtype=int),
        )

        probabilities = model.predict_proba(validation_features)
        positive_index = list(model.classes_).index(1)
        oof_probabilities[validation_indices] = probabilities[:, positive_index]
        oof_counts[validation_indices] += 1

        importance_rows.append(
            pd.DataFrame(
                {
                    "feature": preprocessor.get_feature_names_out(),
                    "importance": model.feature_importances_,
                    "fold": fold_number,
                }
            )
        )

    if not np.isfinite(oof_probabilities).all():
        raise RuntimeError("Not every training row received an OOF probability")
    if not np.array_equal(oof_counts, np.ones(len(training_df), dtype=int)):
        raise RuntimeError("Not every training row received exactly one OOF probability")

    threshold_values = [
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
    ]
    threshold_rows = [
        {
            **threshold_metrics(labels, oof_probabilities, threshold),
            "threshold_source": "fixed_grid",
        }
        for threshold in threshold_values
    ]
    max_f1_row = max(threshold_rows, key=lambda row: float(row["f1"]))
    threshold_rows = [
        *threshold_rows,
        {
            "threshold": float(max_f1_row["threshold"]),
            "tn": max_f1_row["tn"],
            "fp": max_f1_row["fp"],
            "fn": max_f1_row["fn"],
            "tp": max_f1_row["tp"],
            "accuracy": max_f1_row["accuracy"],
            "precision": max_f1_row["precision"],
            "recall": max_f1_row["recall"],
            "f1": max_f1_row["f1"],
            "false_positive_rate": max_f1_row["false_positive_rate"],
            "false_negative_rate": max_f1_row["false_negative_rate"],
            "threshold_source": "validation_max_f1",
        }
    ]
    pd.DataFrame(threshold_rows).to_csv(
        OUTPUT_DIR / "threshold_analysis.csv",
        index=False,
    )

    normal_mask = labels == 0
    normal_df = training_df.loc[normal_mask].copy()
    normal_probabilities = oof_probabilities[normal_mask]
    fp_mask = (
        (normal_probabilities >= 0.50)
        & (labels[normal_mask] == 0)
    )

    pattern_rows_list: list[dict[str, object]] = []
    for column, analysis in [
        ("proto", "proto"),
        ("service", "service"),
        ("state", "state"),
    ]:
        pattern_rows_list.extend(
            pattern_rows(normal_df, fp_mask, column, analysis)
        )
    pattern_rows_list.extend(duration_rows(normal_df, fp_mask))
    for column in [
        "ct_srv_src",
        "ct_dst_ltm",
        "ct_src_dport_ltm",
        "ct_dst_sport_ltm",
    ]:
        if column in normal_df.columns:
            quantiles = normal_df[column].quantile([0, 0.25, 0.5, 0.75, 1])
            if quantiles.nunique() > 1:
                buckets = pd.cut(normal_df[column], bins=quantiles.to_list(), duplicates="drop")
                bucket_fp = pd.Series(fp_mask, index=normal_df.index)
                temp = normal_df.assign(_bucket=buckets)
                for value, group in temp.groupby("_bucket", observed=True):
                    normal_count = len(group)
                    fp_count = int(bucket_fp.loc[group.index].sum())
                    pattern_rows_list.append(
                        {
                            "analysis": f"{column}_quartile",
                            "group": str(value),
                            "normal_rows": normal_count,
                            "false_positives": fp_count,
                            "false_positive_rate": fp_count / normal_count if normal_count else 0.0,
                        }
                    )

    pattern_df = pd.DataFrame(pattern_rows_list)
    pattern_df.to_csv(
        OUTPUT_DIR / "false_positive_patterns.csv",
        index=False,
    )

    importance_frame = pd.concat(importance_rows, ignore_index=True)
    importance_df = (
        importance_frame.groupby("feature", as_index=False)["importance"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(
            columns={
                "mean": "importance_mean",
                "std": "importance_std",
            }
        )
        .sort_values("importance_mean", ascending=False)
    )
    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    threshold_df = pd.DataFrame(threshold_rows)
    plot_df = threshold_df[
        threshold_df["threshold"].isin(threshold_values)
    ]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        plot_df["threshold"],
        plot_df["false_positive_rate"],
        marker="o",
        label="False-positive rate",
    )
    axis.plot(
        plot_df["threshold"],
        plot_df["recall"],
        marker="o",
        label="Attack recall",
    )
    axis.set_xlabel("Classification threshold")
    axis.set_ylabel("Rate")
    axis.set_title("Out-of-fold threshold trade-off")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "threshold_vs_fpr_recall.png", dpi=150)
    plt.close(fig)

    training_hash = sha256_file(TRAINING_PATH)
    write_report(
        training_df,
        threshold_rows,
        pattern_df,
        importance_df,
        labels,
        oof_probabilities,
        fold_shared_groups,
        protected_hashes,
        training_hash,
    )

    protected_after = {
        path.name: sha256_file(path) if path.is_file() else "MISSING"
        for path in PROTECTED_PATHS
    }
    if protected_before != protected_after:
        raise RuntimeError("An existing protected bundle/report artifact changed")

    print(f"training_rows={len(training_df)}")
    print(f"exactly_one_oof_probability={np.array_equal(oof_counts, np.ones(len(training_df), dtype=int))}")
    print(f"shared_feature_groups={fold_shared_groups}")
    print(f"roc_auc={roc_auc_score(labels, oof_probabilities):.6f}")
    print(f"average_precision={average_precision_score(labels, oof_probabilities):.6f}")
    print(f"validation_max_f1_threshold={float(max_f1_row['threshold']):.2f}")
    print(f"training_sha256={training_hash}")
    print(f"git_commit={git_commit_hash() or 'unavailable'}")
    print(f"output_dir={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
