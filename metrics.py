from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from ml_pipeline import (
    attack_probability,
    environment_versions,
    load_bundle,
    project_root,
    sha256_file,
    validate_binary_evaluation_data,
    validate_classification_threshold,
)


LOGGER = logging.getLogger("phase-b-official-evaluation")


def create_named_temp(destination: Path, suffix: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=suffix,
    )
    os.close(file_descriptor)
    return Path(temporary_name)


def evaluate_test_dataframe(
    bundle: Dict[str, object],
    test_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict, float, float, float, float]:
    """Evaluate a saved bundle on one already-cleaned DataFrame; never refit."""
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    threshold = validate_classification_threshold(
        bundle.get("classification_threshold")
    )

    test_df = test_df.copy()
    test_df.columns = test_df.columns.str.strip()
    labels = validate_binary_evaluation_data(test_df)
    test_features = preprocessor.transform(test_df)
    probabilities = attack_probability(model, test_features)
    predictions = (probabilities >= threshold).astype(int)

    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["0 (normal)", "1 (attack)"],
        output_dict=True,
        zero_division=0,
    )
    roc_auc = float(roc_auc_score(labels, probabilities))
    average_precision = float(average_precision_score(labels, probabilities))
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    attack_miss_rate = float(fn / (fn + tp) if (fn + tp) else 0.0)
    false_positive_rate = float(fp / (fp + tn) if (fp + tn) else 0.0)
    return (
        labels,
        probabilities,
        matrix,
        report,
        roc_auc,
        average_precision,
        attack_miss_rate,
        false_positive_rate,
    )


def stage_evaluation_outputs(
    metrics_path: Path,
    report_path: Path,
    confusion_path: Path,
    metrics_text: str,
    markdown_text: str,
    figure,
) -> None:
    """Stage JSON, Markdown, and PNG outputs before coordinated replacement."""
    destinations = [metrics_path, report_path, confusion_path]
    temporary_files: list[Path] = []
    backup_files: dict[Path, Path] = {}
    replaced: list[Path] = []

    try:
        for destination in destinations:
            destination.parent.mkdir(parents=True, exist_ok=True)

        metrics_temp = create_named_temp(metrics_path, ".tmp")
        temporary_files.append(metrics_temp)
        metrics_temp.write_text(metrics_text, encoding="utf-8")
        json.loads(metrics_temp.read_text(encoding="utf-8"))

        report_temp = create_named_temp(report_path, ".tmp")
        temporary_files.append(report_temp)
        report_temp.write_text(markdown_text, encoding="utf-8")
        if not report_temp.read_text(encoding="utf-8").strip():
            raise ValueError("Generated Markdown evaluation report is empty")

        confusion_temp = create_named_temp(confusion_path, ".png")
        temporary_files.append(confusion_temp)
        figure.savefig(confusion_temp, dpi=150)
        if confusion_temp.stat().st_size == 0:
            raise ValueError("Generated confusion-matrix image is empty")

        staged = [
            (metrics_temp, metrics_path),
            (report_temp, report_path),
            (confusion_temp, confusion_path),
        ]

        for _, destination in staged:
            if destination.is_file():
                backup = create_named_temp(destination, ".backup")
                shutil.copy2(destination, backup)
                backup_files[destination] = backup

        try:
            for temporary, destination in staged:
                os.replace(temporary, destination)
                replaced.append(destination)
        except Exception:
            for destination in reversed(replaced):
                backup = backup_files.get(destination)
                if backup is not None and backup.is_file():
                    os.replace(backup, destination)
                    backup_files[destination] = None
                elif destination.is_file():
                    destination.unlink()
            raise
    finally:
        for temporary in temporary_files:
            if temporary.is_file():
                temporary.unlink(missing_ok=True)
        for backup in backup_files.values():
            if isinstance(backup, Path) and backup.is_file():
                backup.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the saved Phase B pipeline once on the official cleaned "
            "UNSW-NB15 test set. Use --force only to explicitly overwrite an "
            "existing official-test report."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Explicitly replace all official-test evaluation outputs.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        help="Saved pipeline bundle. Defaults to the Candidate A bundle.",
    )
    parser.add_argument(
        "--candidate",
        choices=("a", "c"),
        default="a",
        help="Candidate output label: a preserves existing outputs; c uses separate release outputs.",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        help="Optional JSON metrics output path.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        help="Optional Markdown report output path.",
    )
    parser.add_argument(
        "--confusion-output",
        type=Path,
        help="Optional confusion-matrix PNG output path.",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = parse_args()
    root = project_root()
    test_path = root / "archive" / "UNSW_NB15_test_cleaned.csv"
    reports_dir = root / "reports"
    if args.candidate == "c":
        bundle_path = (
            args.bundle
            if args.bundle is not None
            else root / "artifacts" / "candidate_c_phase_b_pipeline.joblib"
        )
        metrics_path = (
            args.metrics_output
            if args.metrics_output is not None
            else reports_dir / "candidate_c_test_metrics.json"
        )
        report_path = (
            args.report_output
            if args.report_output is not None
            else reports_dir / "candidate_c_test_report.md"
        )
        confusion_path = (
            args.confusion_output
            if args.confusion_output is not None
            else reports_dir / "candidate_c_confusion_matrix.png"
        )
    else:
        bundle_path = (
            args.bundle
            if args.bundle is not None
            else root / "artifacts" / "phase_b_pipeline.joblib"
        )
        metrics_path = (
            args.metrics_output
            if args.metrics_output is not None
            else reports_dir / "test_metrics.json"
        )
        report_path = (
            args.report_output
            if args.report_output is not None
            else reports_dir / "test_report.md"
        )
        confusion_path = (
            args.confusion_output
            if args.confusion_output is not None
            else reports_dir / "confusion_matrix.png"
        )
    if not bundle_path.is_absolute():
        bundle_path = root / bundle_path
    if not metrics_path.is_absolute():
        metrics_path = root / metrics_path
    if not report_path.is_absolute():
        report_path = root / report_path
    if not confusion_path.is_absolute():
        confusion_path = root / confusion_path

    existing_outputs = [
        path
        for path in (metrics_path, report_path, confusion_path)
        if path.exists()
    ]
    if existing_outputs and not args.force:
        LOGGER.error("Refusing to overwrite existing official-test outputs:")
        for path in existing_outputs:
            LOGGER.error("  %s", path)
        LOGGER.error(
            "No test data or model bundle was loaded and no file was modified. "
            "Re-run with --force only to replace all official-test outputs."
        )
        return 3

    if not test_path.is_file():
        LOGGER.error("Missing cleaned official test CSV: %s", test_path)
        return 2
    if not bundle_path.is_file():
        LOGGER.error("Missing trained bundle: %s", bundle_path)
        return 2

    bundle = load_bundle(bundle_path)
    threshold = validate_classification_threshold(
        bundle.get("classification_threshold")
    )

    test_df = pd.read_csv(test_path)
    (
        labels,
        _probabilities,
        matrix,
        report,
        roc_auc,
        average_precision,
        attack_miss_rate,
        false_positive_rate,
    ) = evaluate_test_dataframe(bundle, test_df)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    accuracy = float(report["accuracy"])

    attack_category_counts = {}
    if "attack_cat" in test_df.columns:
        attack_category_counts = {
            str(key): int(value)
            for key, value in test_df["attack_cat"].value_counts(dropna=False).items()
        }

    reports_dir.mkdir(parents=True, exist_ok=True)
    test_hash = sha256_file(test_path)
    bundle_hash = sha256_file(bundle_path)
    metrics = {
        "evaluation_type": "final official-test evaluation",
        "training_candidate": "C_capped_multiplicity_5" if args.candidate == "c" else "A_current_cleaned",
        "threshold": threshold,
        "positive_class": 1,
        "model": {
            "selected_model_name": bundle["selected_model_name"],
            "bundle_format": bundle["bundle_format"],
            "bundle_sha256": bundle_hash,
        },
        "data": {
            "cleaned_test_path": "archive/UNSW_NB15_test_cleaned.csv",
            "row_count": int(len(test_df)),
            "sha256": test_hash,
            "class_distribution": {
                "0": int((labels == 0).sum()),
                "1": int((labels == 1).sum()),
            },
            "attack_category_counts_descriptive_only": attack_category_counts,
        },
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": {
            "labels": [0, 1],
            "matrix": matrix.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "roc_auc": roc_auc,
        "average_precision_pr_auc": average_precision,
        "attack_miss_rate": attack_miss_rate,
        "false_positive_rate": false_positive_rate,
        "versions": environment_versions(),
    }
    metrics_text = (
        json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    )

    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], ["Normal (0)", "Attack (1)"])
    axis.set_yticks([0, 1], ["Normal (0)", "Attack (1)"])
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    axis.set_title("Official Test Confusion Matrix")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
            )
    fig.colorbar(image, ax=axis)
    fig.tight_layout()

    class_report = report
    markdown = [
        (
            "# Final Official-Test Evaluation - "
            + ("Candidate C (capped multiplicity 5)"
               if args.candidate == "c"
               else "Candidate A (current cleaned data)")
        ),
        "",
        "This is the final official-test evaluation. The test set was not used for model or threshold selection.",
        "",
        "## Model and data",
        "",
        f"- Selected model: `{bundle['selected_model_name']}`",
        f"- Classification threshold: `{threshold}`",
        f"- Cleaned test rows: {len(test_df)}",
        f"- Cleaned test SHA-256: `{test_hash}`",
        f"- Model bundle SHA-256: `{bundle_hash}`",
        "",
        "## Metrics",
        "",
        f"- Accuracy: {accuracy:.6f}",
        f"- ROC-AUC: {roc_auc:.6f}",
        f"- AP / PR-AUC: {average_precision:.6f}",
        f"- Attack miss rate: {attack_miss_rate:.6f}",
        f"- False-positive rate: {false_positive_rate:.6f}",
        "",
        "## Per-class report",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for name in ["0 (normal)", "1 (attack)"]:
        values = class_report[name]
        markdown.append(
            f"| {name} | {values['precision']:.6f} | {values['recall']:.6f} "
            f"| {values['f1-score']:.6f} | {int(values['support'])} |"
        )
    markdown.extend(
        [
            "",
            "## Macro and weighted averages",
            "",
            f"- Macro precision/recall/F1: "
            f"{class_report['macro avg']['precision']:.6f}/"
            f"{class_report['macro avg']['recall']:.6f}/"
            f"{class_report['macro avg']['f1-score']:.6f}",
            f"- Weighted precision/recall/F1: "
            f"{class_report['weighted avg']['precision']:.6f}/"
            f"{class_report['weighted avg']['recall']:.6f}/"
            f"{class_report['weighted avg']['f1-score']:.6f}",
            "",
            "## Confusion matrix",
            "",
            "|  | Predicted normal | Predicted attack |",
            "|---|---|---|",
            f"| Actual normal | {tn} | {fp} |",
            f"| Actual attack | {fn} | {tp} |",
            "",
            "## Attack-category metadata",
            "",
            "The following counts are descriptive only. Phase A may preserve arbitrary `attack_cat` metadata for identical feature/binary-label training rows, so these counts must not be interpreted as reliable per-category model performance.",
            "",
        ]
    )
    if attack_category_counts:
        markdown.append("| attack_cat | Count |")
        markdown.append("|---|---|")
        for category, count in sorted(attack_category_counts.items()):
            markdown.append(f"| {category} | {count} |")
    else:
        markdown.append("No `attack_cat` column was present.")

    markdown_text = "\n".join(markdown) + "\n"
    try:
        stage_evaluation_outputs(
            metrics_path,
            report_path,
            confusion_path,
            metrics_text,
            markdown_text,
            fig,
        )
    except Exception as exc:
        LOGGER.error("Failed to generate or replace official-test outputs: %s", exc)
        plt.close(fig)
        return 2
    plt.close(fig)

    LOGGER.info("Official test rows: %d", len(test_df))
    LOGGER.info("Selected model: %s", bundle["selected_model_name"])
    LOGGER.info("Accuracy: %.6f", accuracy)
    LOGGER.info("ROC-AUC: %.6f", roc_auc)
    LOGGER.info("AP / PR-AUC: %.6f", average_precision)
    LOGGER.info("Wrote test metrics: %s", metrics_path)
    LOGGER.info("Wrote test report: %s", report_path)
    LOGGER.info("Wrote confusion matrix: %s", confusion_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
