from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from ml_pipeline import (
    class_distribution,
    cross_validate,
    environment_versions,
    fixed_model_factories,
    git_commit_hash,
    json_safe_parameters,
    load_bundle,
    project_root,
    save_bundle,
    select_model,
    sha256_file,
    validate_binary_training_data,
)
from preprocessor import Preprocessor


LOGGER = logging.getLogger("phase-b-training")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run leak-free Phase B grouped cross-validation and training."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Explicitly overwrite existing Phase B training bundle and reports.",
    )
    parser.add_argument(
        "--candidate",
        choices=("a", "c"),
        default="c",
        help="Training treatment: a=existing cleaned data, c=capped multiplicity.",
    )
    return parser.parse_args()


def format_fold_score_table(
    fold_records: list[dict],
    summaries: dict,
) -> str:
    """Format fixed-model fold and summary metrics as Markdown tables."""
    lines = []
    lines.append(
        "| Model | Fold AP | Fold ROC-AUC | Fold Attack Precision "
        "| Fold Attack Recall | Fold Attack F1 | Fold Accuracy |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|"
    )

    for model_name in fixed_model_factories():
        ap_values = [
            fold["models"][model_name]["average_precision"]
            for fold in fold_records
        ]
        roc_values = [
            fold["models"][model_name]["roc_auc"]
            for fold in fold_records
        ]
        precision_values = [
            fold["models"][model_name]["attack_precision"]
            for fold in fold_records
        ]
        recall_values = [
            fold["models"][model_name]["attack_recall"]
            for fold in fold_records
        ]
        f1_values = [
            fold["models"][model_name]["attack_f1"]
            for fold in fold_records
        ]
        accuracy_values = [
            fold["models"][model_name]["accuracy"]
            for fold in fold_records
        ]

        ap_text = ", ".join(f"{value:.6f}" for value in ap_values)
        roc_text = ", ".join(f"{value:.6f}" for value in roc_values)
        precision_text = ", ".join(
            f"{value:.6f}" for value in precision_values
        )
        recall_text = ", ".join(
            f"{value:.6f}" for value in recall_values
        )
        f1_text = ", ".join(f"{value:.6f}" for value in f1_values)
        accuracy_text = ", ".join(
            f"{value:.6f}" for value in accuracy_values
        )

        row = (
            f"| {model_name} | {ap_text} | {roc_text} | "
            f"{precision_text} | {recall_text} | {f1_text} | "
            f"{accuracy_text} |"
        )
        lines.append(row)

    lines.append("")
    lines.append("## Mean and standard deviation")
    lines.append(
        "| Model | AP mean | AP std | ROC-AUC mean | ROC-AUC std "
        "| Attack Precision mean/std | Attack Recall mean/std "
        "| Attack F1 mean/std | Accuracy mean/std |"
    )
    lines.append(
        "|---|---|---|---|---|---|---|---|"
    )
    for model_name, summary in summaries.items():
        ap_mean = summary["average_precision"]["mean"]
        ap_std = summary["average_precision"]["std"]
        roc_mean = summary["roc_auc"]["mean"]
        roc_std = summary["roc_auc"]["std"]
        precision_mean = summary["attack_precision"]["mean"]
        precision_std = summary["attack_precision"]["std"]
        recall_mean = summary["attack_recall"]["mean"]
        recall_std = summary["attack_recall"]["std"]
        f1_mean = summary["attack_f1"]["mean"]
        f1_std = summary["attack_f1"]["std"]
        accuracy_mean = summary["accuracy"]["mean"]
        accuracy_std = summary["accuracy"]["std"]

        row = (
            f"| {model_name} "
            f"| {ap_mean:.6f} | {ap_std:.6f} "
            f"| {roc_mean:.6f} | {roc_std:.6f} "
            f"| {precision_mean:.6f}/{precision_std:.6f} "
            f"| {recall_mean:.6f}/{recall_std:.6f} "
            f"| {f1_mean:.6f}/{f1_std:.6f} "
            f"| {accuracy_mean:.6f}/{accuracy_std:.6f} |"
        )
        lines.append(row)
    return "\n".join(lines)


def create_named_temp(destination: Path, suffix: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=suffix,
    )
    os.close(file_descriptor)
    return Path(temporary_name)


def safe_json_text(value: object) -> str:
    return json.dumps(
        json_safe_parameters(value),
        indent=2,
        sort_keys=True,
        ensure_ascii=True,
    ) + "\n"


def stage_training_outputs(
    bundle_path: Path,
    json_path: Path,
    markdown_path: Path,
    bundle_args: tuple,
    json_text: str,
    markdown_text: str,
) -> None:
    """Stage all training outputs and replace destinations only after validation."""
    temporary_files: list[Path] = []
    backup_files: dict[Path, Path] = {}
    replacements: list[tuple[Path, Path]] = []

    try:
        bundle_destination = bundle_path
        json_destination = json_path
        markdown_destination = markdown_path

        bundle_temp = create_named_temp(
            bundle_destination,
            ".tmp",
        )
        temporary_files.append(bundle_temp)
        save_bundle(bundle_temp, *bundle_args)

        json_temp = create_named_temp(json_destination, ".tmp")
        temporary_files.append(json_temp)
        json_temp.write_text(json_text, encoding="utf-8")
        json.loads(json_temp.read_text(encoding="utf-8"))

        markdown_temp = create_named_temp(markdown_destination, ".tmp")
        temporary_files.append(markdown_temp)
        markdown_temp.write_text(markdown_text, encoding="utf-8")
        if not markdown_temp.read_text(encoding="utf-8").strip():
            raise ValueError("Generated Markdown training report is empty")

        load_bundle(bundle_temp)

        replacements = [
            (bundle_temp, bundle_destination),
            (json_temp, json_destination),
            (markdown_temp, markdown_destination),
        ]

        for _, destination in replacements:
            if destination.is_file():
                backup = create_named_temp(destination, ".backup")
                shutil.copy2(destination, backup)
                backup_files[destination] = backup

        replaced: list[tuple[Path, Path]] = []
        try:
            for temporary, destination in replacements:
                os.replace(temporary, destination)
                replaced.append((temporary, destination))
        except Exception:
            for _, destination in reversed(replaced):
                backup = backup_files.get(destination)
                if backup is not None and backup.is_file():
                    os.replace(backup, destination)
                elif destination.is_file():
                    destination.unlink()
            raise
    finally:
        for temporary in temporary_files:
            if temporary.is_file():
                temporary.unlink(missing_ok=True)
        for backup in backup_files.values():
            if backup.is_file():
                backup.unlink(missing_ok=True)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args = parse_args()
    root = project_root()
    candidate = args.candidate
    if candidate == "c":
        training_path = root / "archive" / "UNSW_NB15_train_capped.csv"
        bundle_path = root / "artifacts" / "candidate_c_phase_b_pipeline.joblib"
        json_path = root / "reports" / "training_results_candidate_c.json"
        markdown_path = root / "reports" / "training_report_candidate_c.md"
        candidate_label = "C_capped_multiplicity_5"
    else:
        training_path = root / "archive" / "UNSW_NB15_train_cleaned.csv"
        bundle_path = root / "artifacts" / "phase_b_pipeline.joblib"
        json_path = root / "reports" / "training_results.json"
        markdown_path = root / "reports" / "training_report.md"
        candidate_label = "A_current_cleaned"
    reports_dir = root / "reports"

    official_outputs = [
        reports_dir / "test_metrics.json",
        reports_dir / "test_report.md",
        reports_dir / "confusion_matrix.png",
    ]
    existing_official_outputs = [
        path for path in official_outputs if path.exists()
    ]
    if candidate == "a" and existing_official_outputs:
        LOGGER.error(
            "Refusing to retrain because existing official-test evaluation "
            "outputs are present:"
        )
        for path in existing_official_outputs:
            LOGGER.error("  %s", path)
        LOGGER.error(
            "Archive or deliberately remove the previous official-test "
            "outputs before starting a new model/evaluation cycle."
        )
        return 3

    training_outputs = [bundle_path, json_path, markdown_path]
    existing_training_outputs = [
        path for path in training_outputs if path.exists()
    ]
    if existing_training_outputs and not args.force:
        LOGGER.error(
            "Refusing to overwrite existing Phase B training outputs:"
        )
        for path in existing_training_outputs:
            LOGGER.error("  %s", path)
        LOGGER.error(
            "No training data was loaded and no output was modified. "
            "Re-run with --force only to intentionally replace training outputs."
        )
        return 3

    if not training_path.is_file():
        LOGGER.error("Missing cleaned training CSV: %s", training_path)
        return 2

    training_df = pd.read_csv(training_path)
    training_df.columns = training_df.columns.str.strip()
    try:
        validate_binary_training_data(training_df)
    except ValueError as exc:
        LOGGER.error("Invalid cleaned training data: %s", exc)
        return 2

    cv_configuration, summaries, fold_records = cross_validate(training_df)
    selected_model_name, selection_rationale = select_model(summaries)

    preprocessor = Preprocessor()
    preprocessor.fit(training_df)
    training_features = preprocessor.transform(training_df)
    training_labels = training_df["label"].to_numpy(dtype=int)
    selected_model = fixed_model_factories()[selected_model_name]
    selected_model.fit(training_features, training_labels)

    reports_dir.mkdir(parents=True, exist_ok=True)
    distribution = class_distribution(training_labels)
    training_hash = sha256_file(training_path)
    versions = environment_versions()
    candidate_parameters = {
        name: json_safe_parameters(estimator.get_params(deep=True))
        for name, estimator in fixed_model_factories().items()
    }
    selected_parameters = json_safe_parameters(
        selected_model.get_params(deep=True)
    )
    result = {
        "dataset": {
            "cleaned_training_path": str(
                training_path.relative_to(root).as_posix()
            ),
            "training_candidate": candidate_label,
            "capped_multiplicity": 5 if candidate == "c" else None,
            "row_count": int(len(training_df)),
            "class_distribution": distribution,
            "sha256": training_hash,
        },
        "cross_validation": cv_configuration,
        "folds": fold_records,
        "model_summaries": summaries,
        "selection": {
            "selected_model": selected_model_name,
            "rationale": selection_rationale,
            "rule": "Select primarily by mean average precision (PR-AUC). If a simpler model is within 0.002 mean AP of the best, select the simplest eligible model.",
            "simplicity_order": [
                "DummyClassifier",
                "DecisionTreeClassifier",
                "RandomForestClassifier",
                "HistGradientBoostingClassifier",
            ],
        },
        "candidate_model_parameters": candidate_parameters,
        "selected_model_parameters": selected_parameters,
        "selected_model_class": type(selected_model).__name__,
        "classification_threshold": 0.5,
        "random_seeds": {"numpy_python_sklearn": 42},
        "versions": versions,
        "git_commit": git_commit_hash(root),
        "official_test_used": False,
        "official_test_note": "The official test set was not used during training, model selection, or threshold selection.",
    }
    json_text = safe_json_text(result)

    markdown = [
        f"# Phase B Training Report - {candidate_label}",
        "",
        "## Dataset",
        "",
        f"- Cleaned training rows: {len(training_df)}",
        f"- Class 0: {distribution['0']}",
        f"- Class 1 (attack): {distribution['1']}",
        f"- SHA-256: `{training_hash}`",
        f"- Git commit: `{result['git_commit'] or 'unavailable'}`",
        "",
        "## Cross-validation",
        "",
        "- Split: StratifiedGroupKFold",
        "- 5 folds, shuffled with random seed 42",
        "- Stratified by binary `label` only",
        "- Groups: SHA-256 hashes of canonical raw feature values excluding `id`, `label`, and `attack_cat`",
        "",
        "| Fold | Train rows | Validation rows | Train 0/1 | Validation 0/1 | Shared groups |",
        "|---|---|---|---|---|---|",
    ]
    for fold in fold_records:
        train_counts = fold["train_class_counts"]
        validation_counts = fold["validation_class_counts"]
        markdown.append(
            f"| {fold['fold']} | {fold['train_rows']} | {fold['validation_rows']} "
            f"| {train_counts['0']}/{train_counts['1']} "
            f"| {validation_counts['0']}/{validation_counts['1']} "
            f"| {fold['shared_group_count']} |"
        )
    markdown.extend(
        [
            "",
            format_fold_score_table(fold_records, summaries),
            "",
            "## Selection",
            "",
            f"- Selected model: `{selected_model_name}`",
            f"- Rationale: {selection_rationale}",
            "- Rule: rank by mean average precision (AP/PR-AUC); if a simpler model is within 0.002 of the best mean AP, select it by simplicity order: Dummy, Decision Tree, Random Forest, HistGradientBoosting.",
            "",
            "## Reproducibility",
            "",
            f"- Python: {versions['python']}",
            f"- pandas: {versions['pandas']}",
            f"- NumPy: {versions['numpy']}",
            f"- scikit-learn: {versions['scikit_learn']}",
            f"- joblib: {versions['joblib']}",
            f"- matplotlib: {versions['matplotlib']}",
            "- Random seed: 42",
            "- The official test set was not used during training, model selection, or threshold selection.",
            "",
        ]
    )
    markdown_text = "\n".join(markdown)
    bundle_args = (
        preprocessor,
        selected_model,
        training_df,
        selected_model_name,
        selection_rationale,
        cv_configuration,
    )
    try:
        stage_training_outputs(
            bundle_path,
            json_path,
            markdown_path,
            bundle_args,
            json_text,
            markdown_text,
        )
    except Exception as exc:
        LOGGER.error("Failed to generate or replace training outputs: %s", exc)
        return 2

    LOGGER.info("Training rows: %d", len(training_df))
    LOGGER.info("Selected model: %s", selected_model_name)
    LOGGER.info("Saved bundle: %s", bundle_path)
    LOGGER.info("Wrote training JSON: %s", json_path)
    LOGGER.info("Wrote training report: %s", markdown_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
