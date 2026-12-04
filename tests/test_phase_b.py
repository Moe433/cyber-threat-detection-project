from __future__ import annotations

import tempfile
import unittest
import os
from pathlib import Path
import argparse
import importlib.util
from unittest.mock import patch

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyClassifier

import ml_pipeline
import metrics
from ml_pipeline import (
    attack_probability,
    build_feature_groups,
    cross_validate,
    load_bundle,
    save_bundle,
    select_model,
    summarize_folds,
    validate_binary_evaluation_data,
    validate_classification_threshold,
    validate_bundle,
)
from preprocessor import Preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_MODEL_SPEC = importlib.util.spec_from_file_location(
    "phase_b_train_model",
    PROJECT_ROOT / "train-model.py",
)
if TRAIN_MODEL_SPEC is None or TRAIN_MODEL_SPEC.loader is None:
    raise RuntimeError("Unable to load train-model.py for testing")
train_model_module = importlib.util.module_from_spec(TRAIN_MODEL_SPEC)
TRAIN_MODEL_SPEC.loader.exec_module(train_model_module)

DATA_CLEAN_SPEC = importlib.util.spec_from_file_location(
    "phase_a_data_clean",
    PROJECT_ROOT / "data-cleant.py",
)
if DATA_CLEAN_SPEC is None or DATA_CLEAN_SPEC.loader is None:
    raise RuntimeError("Unable to load data-cleant.py for testing")
data_clean_module = importlib.util.module_from_spec(DATA_CLEAN_SPEC)
DATA_CLEAN_SPEC.loader.exec_module(data_clean_module)


class PreprocessorTests(unittest.TestCase):
    def synthetic_training_data(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": range(20),
                "attack_cat": ["Normal" if i % 2 == 0 else "Exploit" for i in range(20)],
                "dur": np.arange(20, dtype=float),
                "proto": ["tcp" if i % 3 else "udp" for i in range(20)],
                "service": ["-" if i % 4 else "http" for i in range(20)],
                "state": ["FIN" if i % 2 else "CON" for i in range(20)],
                "label": [i % 2 for i in range(20)],
            }
        )

    def test_fit_transform_excludes_identifiers_and_handles_unknown(self) -> None:
        frame = self.synthetic_training_data()
        preprocessor = Preprocessor().fit(frame)
        result = preprocessor.transform(
            pd.DataFrame(
                {
                    "dur": [1.0, np.nan],
                    "proto": ["tcp", "UNSEEN"],
                    "service": [None, "smtp"],
                    "state": ["FIN", "UNSEEN"],
                }
            )
        )

        self.assertNotIn("id", preprocessor.feature_columns_)
        self.assertNotIn("attack_cat", preprocessor.feature_columns_)
        self.assertNotIn("label", preprocessor.feature_columns_)
        self.assertEqual(len(result), 2)
        self.assertFalse(result.isna().any().any())
        self.assertFalse(np.isinf(result.to_numpy()).any())
        self.assertIn(-1.0, result["proto"].to_numpy())

    def test_invalid_training_labels_are_rejected(self) -> None:
        frame = self.synthetic_training_data()
        frame.loc[0, "label"] = 2
        with self.assertRaisesRegex(ValueError, "binary 0/1"):
            ml_pipeline.validate_binary_training_data(frame)

    def test_missing_training_label_is_rejected(self) -> None:
        frame = self.synthetic_training_data()
        frame.loc[0, "label"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing labels"):
            ml_pipeline.validate_binary_training_data(frame)


class CrossValidationTests(unittest.TestCase):
    def test_conflict_clean_and_multiplicity_cap_is_deterministic(self) -> None:
        frame = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 6, 7, 8],
                "attack_cat": ["A"] * 8,
                "dur": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0],
                "proto": ["tcp"] * 8,
                "service": ["-"] * 8,
                "state": ["FIN"] * 8,
                "label": [0, 0, 0, 0, 0, 0, 1, 0],
            }
        )
        original = frame
        conflict_cleaned = data_clean_module._conflict_clean_and_cap(original)
        self.assertEqual(len(conflict_cleaned), 5)
        self.assertEqual(conflict_cleaned["label"].nunique(), 1)
        group_sizes = conflict_cleaned.groupby(
            ["dur", "proto", "service", "state"],
            dropna=False,
        ).size()
        self.assertLessEqual(int(group_sizes.max()), 5)
    def test_feature_discovery_and_grouping_do_not_mutate_columns(self) -> None:
        frame = pd.DataFrame(
            {
                " dur ": [1.0, 2.0],
                " proto ": ["tcp", "udp"],
                " id ": [10, 11],
                " label ": [0, 1],
            }
        )
        original_columns = list(frame.columns)

        features = ml_pipeline.raw_feature_columns(frame)
        groups = build_feature_groups(frame)

        self.assertEqual(list(frame.columns), original_columns)
        self.assertEqual(features, ["dur", "proto"])
        self.assertEqual(len(groups), 2)

    def test_duplicate_normalized_column_names_are_rejected(self) -> None:
        frame = pd.DataFrame([[1.0, 2.0]], columns=[" dur", "dur "])
        with self.assertRaisesRegex(ValueError, "collision"):
            ml_pipeline.raw_feature_columns(frame)
        with self.assertRaisesRegex(ValueError, "collision"):
            build_feature_groups(frame)

    def test_feature_hash_excludes_id_label_and_attack_cat_and_handles_missing(self) -> None:
        frame = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "label": [0, 1, 0],
                "attack_cat": ["A", "B", "C"],
                "proto": ["tcp", "tcp", None],
                "x": [10.0, 10.0, np.nan],
            }
        )
        groups = build_feature_groups(frame)
        self.assertEqual(groups.iloc[0], groups.iloc[1])

    def test_duplicate_feature_rows_share_one_group(self) -> None:
        frame = pd.DataFrame(
            {
                "id": [10, 11],
                "label": [0, 1],
                "attack_cat": ["Normal", "Exploit"],
                "proto": ["tcp", "tcp"],
                "dur": [1.0, 1.0],
            }
        )
        groups = build_feature_groups(frame)
        self.assertEqual(groups.iloc[0], groups.iloc[1])

    def test_cross_validation_uses_cloned_estimators_and_no_shared_groups(self) -> None:
        frames = []
        for group_index in range(10):
            for repeat in range(3):
                frames.append(
                    {
                        "id": group_index * 10 + repeat,
                        "attack_cat": "metadata",
                        "dur": float(group_index),
                        "proto": "tcp" if group_index % 2 == 0 else "udp",
                        "label": group_index % 2,
                    }
                )
        frame = pd.DataFrame(frames)

        with patch(
            "ml_pipeline.fixed_model_factories",
            return_value={"DummyClassifier": DummyClassifier(strategy="most_frequent")},
        ), patch("ml_pipeline.clone", wraps=clone) as clone_spy:
            cv, summaries, folds = cross_validate(frame)

        self.assertEqual(cv["n_splits"], 5)
        self.assertTrue(all(fold["shared_group_count"] == 0 for fold in folds))
        self.assertEqual(len(folds), 5)
        self.assertEqual(clone_spy.call_count, 5)
        self.assertIn("DummyClassifier", summaries)


class ProbabilityAndSelectionTests(unittest.TestCase):
    class ProbabilityModel:
        def __init__(self, probabilities, classes):
            self._probabilities = probabilities
            self.classes_ = np.asarray(classes)

        def predict_proba(self, features):
            return self._probabilities

    def test_positive_class_probability_when_class_one_is_not_first(self) -> None:
        model = self.ProbabilityModel(
            np.array([[0.8, 0.2], [0.3, 0.7]]),
            [1, 0],
        )
        features = pd.DataFrame({"x": [1.0, 2.0]})
        probabilities = attack_probability(model, features)
        np.testing.assert_array_equal(probabilities, np.array([0.8, 0.3]))

    def test_invalid_probability_shapes_and_nonfinite_values_are_rejected(self) -> None:
        features = pd.DataFrame({"x": [1.0, 2.0]})
        invalid_outputs = [
            np.array([0.2, 0.8]),
            np.array([[0.2], [0.8]]),
            np.array([[0.8, np.nan], [0.3, 0.7]]),
            np.array([[0.8, 1.2], [0.3, 0.7]]),
        ]
        for output in invalid_outputs:
            with self.subTest(output=output):
                model = self.ProbabilityModel(output, [0, 1])
                with self.assertRaises(ValueError):
                    attack_probability(model, features)

    def test_probability_row_mismatch_missing_positive_and_missing_predict_proba(self) -> None:
        features = pd.DataFrame({"x": [1.0, 2.0]})
        wrong_rows = self.ProbabilityModel(
            np.array([[0.8, 0.2]]),
            [0, 1],
        )
        with self.assertRaisesRegex(ValueError, "row count"):
            attack_probability(wrong_rows, features)

        missing_positive = self.ProbabilityModel(
            np.array([[0.2], [0.8]]),
            [0, 2],
        )
        with self.assertRaisesRegex(ValueError, "positive class"):
            attack_probability(missing_positive, features)

        class MissingPredictProba:
            classes_ = np.array([0, 1])

        with self.assertRaisesRegex(ValueError, "predict_proba"):
            attack_probability(MissingPredictProba(), features)

    def test_empty_fold_summaries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty fold"):
            summarize_folds([])

    def test_empty_and_unsupported_model_selection_inputs_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            select_model({})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            select_model(
                {
                    "UnsupportedClassifier": {
                        "average_precision": {"mean": 0.99, "std": 0.01}
                    }
                }
            )


class BundleAndValidationTests(unittest.TestCase):
    def synthetic_bundle_components(self):
        frame = pd.DataFrame(
            {
                "id": range(12),
                "attack_cat": ["A"] * 12,
                "x": np.arange(12, dtype=float),
                "proto": ["tcp" if i % 2 else "udp" for i in range(12)],
                "label": [i % 2 for i in range(12)],
            }
        )
        preprocessor = Preprocessor().fit(frame)
        features = preprocessor.transform(frame)
        model = DummyClassifier(strategy="most_frequent").fit(
            features,
            frame["label"].to_numpy(dtype=int),
        )
        bundle = {
            "bundle_format": "phase-b-v1",
            "preprocessor": preprocessor,
            "model": model,
            "raw_feature_names": ml_pipeline.raw_feature_columns(frame),
            "output_feature_names": preprocessor.get_feature_names_out(),
            "selected_model_name": "DummyClassifier",
            "selection_rationale": "test rationale",
            "classification_threshold": 0.5,
            "positive_class": 1,
            "model_parameters": {"strategy": "most_frequent"},
            "cv_configuration": {"n_splits": 5},
            "random_seed": 42,
        }
        return frame, bundle

    def test_model_preprocessor_feature_count_mismatch_is_rejected(self) -> None:
        _, bundle = self.synthetic_bundle_components()
        bundle["model"].n_features_in_ = len(
            bundle["output_feature_names"]
        ) + 1
        with self.assertRaisesRegex(ValueError, "n_features_in_|output features"):
            validate_bundle(bundle)

    def test_unfitted_preprocessor_is_rejected(self) -> None:
        _, bundle = self.synthetic_bundle_components()
        bundle["preprocessor"]._reset()
        with self.assertRaisesRegex(ValueError, "not fitted"):
            validate_bundle(bundle)

    def test_temporary_file_is_cleaned_when_bundle_save_fails(self) -> None:
        frame, bundle = self.synthetic_bundle_components()
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "pipeline.joblib"
            with patch.object(
                ml_pipeline.joblib,
                "dump",
                side_effect=RuntimeError("synthetic dump failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "dump failure"):
                    save_bundle(
                        destination,
                        bundle["preprocessor"],
                        bundle["model"],
                        frame,
                        "DummyClassifier",
                        "test rationale",
                        {"n_splits": 5},
                    )
            temporary_files = list(
                destination.parent.glob(".pipeline.joblib.*.tmp")
            )
            self.assertEqual(temporary_files, [])

    def test_bundle_save_load_and_threshold_validation(self) -> None:
        frame = pd.DataFrame(
            {
                "id": range(12),
                "attack_cat": ["A"] * 12,
                "x": np.arange(12, dtype=float),
                "proto": ["tcp" if i % 2 else "udp" for i in range(12)],
                "label": [i % 2 for i in range(12)],
            }
        )
        preprocessor = Preprocessor().fit(frame)
        features = preprocessor.transform(frame)
        model = DummyClassifier(strategy="most_frequent").fit(
            features,
            frame["label"].to_numpy(dtype=int),
        )

        with tempfile.TemporaryDirectory() as directory:
            bundle_path = Path(directory) / "pipeline.joblib"
            save_bundle(
                bundle_path,
                preprocessor,
                model,
                frame,
                "DummyClassifier",
                "test rationale",
                {"n_splits": 5},
            )
            bundle = load_bundle(bundle_path)
            self.assertEqual(bundle["classification_threshold"], 0.5)
            self.assertIsInstance(bundle["preprocessor"], Preprocessor)
            inference_features = bundle["preprocessor"].transform(frame)
            predictions = bundle["model"].predict(inference_features)
            self.assertEqual(len(predictions), len(frame))

            corrupt_path = Path(directory) / "corrupt.joblib"
            corrupt = dict(bundle)
            corrupt["classification_threshold"] = 1.5
            import joblib

            joblib.dump(corrupt, corrupt_path)
            with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                load_bundle(corrupt_path)

    def test_evaluation_labels_validation(self) -> None:
        valid = pd.DataFrame({"label": [0, 1]})
        np.testing.assert_array_equal(
            validate_binary_evaluation_data(valid),
            np.array([0, 1]),
        )

        for frame, message in [
            (pd.DataFrame({"other": [0, 1]}), "missing.*label"),
            (pd.DataFrame({"label": [0, None]}), "missing labels"),
            (pd.DataFrame({"label": [0, 2]}), "0/1"),
            (pd.DataFrame({"label": [0, 0]}), "both binary"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    validate_binary_evaluation_data(frame)

    def test_threshold_validation(self) -> None:
        self.assertEqual(validate_classification_threshold(0.5), 0.5)
        for value in [-0.1, 1.1, "0.5", True, np.nan, np.inf]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_classification_threshold(value)


class TrainingWorkflowTests(unittest.TestCase):
    def test_markdown_score_formatting_across_models_and_folds(self) -> None:
        fold_records = [
            {
                "models": {
                    "DummyClassifier": {
                        "average_precision": 0.4875,
                        "roc_auc": 0.5000,
                        "attack_precision": 0.0,
                        "attack_recall": 0.0,
                        "attack_f1": 0.0,
                        "accuracy": 0.5124,
                    },
                    "DecisionTreeClassifier": {
                        "average_precision": 0.9701,
                        "roc_auc": 0.9781,
                        "attack_precision": 0.8922,
                        "attack_recall": 0.9444,
                        "attack_f1": 0.9176,
                        "accuracy": 0.9173,
                    },
                    "RandomForestClassifier": {
                        "average_precision": 0.9836,
                        "roc_auc": 0.9856,
                        "attack_precision": 0.9148,
                        "attack_recall": 0.9455,
                        "attack_f1": 0.9299,
                        "accuracy": 0.9305,
                    },
                    "HistGradientBoostingClassifier": {
                        "average_precision": 0.9832,
                        "roc_auc": 0.9850,
                        "attack_precision": 0.9135,
                        "attack_recall": 0.9452,
                        "attack_f1": 0.9291,
                        "accuracy": 0.9297,
                    },
                }
            },
            {
                "models": {
                    "DummyClassifier": {
                        "average_precision": 0.4876,
                        "roc_auc": 0.5001,
                        "attack_precision": 0.0,
                        "attack_recall": 0.0,
                        "attack_f1": 0.0,
                        "accuracy": 0.5125,
                    },
                    "DecisionTreeClassifier": {
                        "average_precision": 0.9717,
                        "roc_auc": 0.9789,
                        "attack_precision": 0.8860,
                        "attack_recall": 0.9549,
                        "attack_f1": 0.9192,
                        "accuracy": 0.9181,
                    },
                    "RandomForestClassifier": {
                        "average_precision": 0.9844,
                        "roc_auc": 0.9861,
                        "attack_precision": 0.9158,
                        "attack_recall": 0.9501,
                        "attack_f1": 0.9326,
                        "accuracy": 0.9331,
                    },
                    "HistGradientBoostingClassifier": {
                        "average_precision": 0.9837,
                        "roc_auc": 0.9853,
                        "attack_precision": 0.9152,
                        "attack_recall": 0.9507,
                        "attack_f1": 0.9326,
                        "accuracy": 0.9330,
                    },
                }
            },
        ]
        summaries = {
            "DummyClassifier": {
                metric: {"mean": 0.5, "std": 0.1}
                for metric in (
                    "average_precision",
                    "roc_auc",
                    "attack_precision",
                    "attack_recall",
                    "attack_f1",
                    "accuracy",
                )
            },
            "DecisionTreeClassifier": {
                metric: {"mean": 0.9, "std": 0.05}
                for metric in (
                    "average_precision",
                    "roc_auc",
                    "attack_precision",
                    "attack_recall",
                    "attack_f1",
                    "accuracy",
                )
            },
            "RandomForestClassifier": {
                metric: {"mean": 0.93, "std": 0.02}
                for metric in (
                    "average_precision",
                    "roc_auc",
                    "attack_precision",
                    "attack_recall",
                    "attack_f1",
                    "accuracy",
                )
            },
            "HistGradientBoostingClassifier": {
                metric: {"mean": 0.92, "std": 0.03}
                for metric in (
                    "average_precision",
                    "roc_auc",
                    "attack_precision",
                    "attack_recall",
                    "attack_f1",
                    "accuracy",
                )
            },
        }

        markdown = train_model_module.format_fold_score_table(
            fold_records,
            summaries,
        )

        self.assertIn("| DummyClassifier |", markdown)
        self.assertIn("| DecisionTreeClassifier |", markdown)
        self.assertIn("0.487500", markdown)
        self.assertIn("0.971700", markdown)
        self.assertIn("## Mean and standard deviation", markdown)

    def test_selected_model_parameters_match_estimator(self) -> None:
        estimator = DummyClassifier(strategy="most_frequent")
        actual = ml_pipeline.json_safe_parameters(estimator.get_params(deep=True))
        self.assertEqual(actual["strategy"], "most_frequent")
        self.assertEqual(actual["random_state"], None)

    def test_existing_outputs_unchanged_when_staged_bundle_generation_fails(self) -> None:
        _, bundle = BundleAndValidationTests().synthetic_bundle_components()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle_path = root / "artifacts" / "phase_b_pipeline.joblib"
            json_path = root / "reports" / "training_results.json"
            markdown_path = root / "reports" / "training_report.md"
            bundle_path.parent.mkdir(parents=True)
            json_path.parent.mkdir(parents=True)
            bundle_path.write_bytes(b"existing bundle")
            json_path.write_text("existing json", encoding="utf-8")
            markdown_path.write_text("existing markdown", encoding="utf-8")

            frame = BundleAndValidationTests().synthetic_bundle_components()[0]
            bundle_args = (
                bundle["preprocessor"],
                bundle["model"],
                frame,
                "DummyClassifier",
                "test rationale",
                {"n_splits": 5},
            )

            with patch.object(
                ml_pipeline.joblib,
                "dump",
                side_effect=RuntimeError("synthetic bundle failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "bundle failure"):
                    train_model_module.stage_training_outputs(
                        bundle_path,
                        json_path,
                        markdown_path,
                        bundle_args,
                        '{"ok": true}\n',
                        "# test\n",
                    )

            self.assertEqual(bundle_path.read_bytes(), b"existing bundle")
            self.assertEqual(
                json_path.read_text(encoding="utf-8"),
                "existing json",
            )
            self.assertEqual(
                markdown_path.read_text(encoding="utf-8"),
                "existing markdown",
            )

    def test_temporary_outputs_cleaned_when_report_generation_fails(self) -> None:
        _, bundle = BundleAndValidationTests().synthetic_bundle_components()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle_path = root / "artifacts" / "phase_b_pipeline.joblib"
            json_path = root / "reports" / "training_results.json"
            markdown_path = root / "reports" / "training_report.md"
            bundle_path.parent.mkdir(parents=True)
            json_path.parent.mkdir(parents=True)
            frame = BundleAndValidationTests().synthetic_bundle_components()[0]
            bundle_args = (
                bundle["preprocessor"],
                bundle["model"],
                frame,
                "DummyClassifier",
                "test rationale",
                {"n_splits": 5},
            )

            with patch.object(
                train_model_module.json,
                "loads",
                side_effect=ValueError("synthetic report failure"),
            ):
                with self.assertRaisesRegex(ValueError, "report failure"):
                    train_model_module.stage_training_outputs(
                        bundle_path,
                        json_path,
                        markdown_path,
                        bundle_args,
                        "not valid json",
                        "# test\n",
                    )

            self.assertFalse(bundle_path.exists())
            self.assertFalse(json_path.exists())
            self.assertFalse(markdown_path.exists())
            self.assertEqual(list(bundle_path.parent.glob(".*.tmp")), [])
            self.assertEqual(list(json_path.parent.glob(".*.tmp")), [])


class EvaluationReliabilityTests(unittest.TestCase):
    def test_evaluation_never_fits_model_or_preprocessor(self) -> None:
        frame = pd.DataFrame(
            {
                "dur": [1.0, 2.0, 3.0, 4.0],
                "proto": ["tcp", "udp", "tcp", "udp"],
                "label": [0, 1, 0, 1],
            }
        )
        preprocessor = Preprocessor().fit(frame)
        features = preprocessor.transform(frame)
        model = DummyClassifier(strategy="most_frequent").fit(
            features,
            frame["label"].to_numpy(dtype=int),
        )
        bundle = {
            "bundle_format": "phase-b-v1",
            "preprocessor": preprocessor,
            "model": model,
            "raw_feature_names": ml_pipeline.raw_feature_columns(frame),
            "output_feature_names": preprocessor.get_feature_names_out(),
            "selected_model_name": "DummyClassifier",
            "selection_rationale": "test",
            "classification_threshold": 0.5,
            "positive_class": 1,
            "model_parameters": {"strategy": "most_frequent"},
            "cv_configuration": {"n_splits": 5},
            "random_seed": 42,
        }

        with patch.object(
            preprocessor,
            "fit",
            side_effect=AssertionError("preprocessor fit must not run"),
        ), patch.object(
            model,
            "fit",
            side_effect=AssertionError("model fit must not run"),
        ):
            labels, probabilities, matrix, report, *_ = (
                metrics.evaluate_test_dataframe(bundle, frame)
            )

        self.assertEqual(len(labels), 4)
        self.assertEqual(len(probabilities), 4)
        self.assertEqual(matrix.shape, (2, 2))
        self.assertIn("accuracy", report)

    def test_evaluation_uses_bundle_threshold(self) -> None:
        frame = pd.DataFrame(
            {
                "dur": [1.0, 2.0],
                "proto": ["tcp", "udp"],
                "label": [0, 1],
            }
        )
        preprocessor = Preprocessor().fit(frame)
        features = preprocessor.transform(frame)
        model = DummyClassifier(strategy="most_frequent").fit(
            features,
            frame["label"].to_numpy(dtype=int),
        )
        bundle = {
            "bundle_format": "phase-b-v1",
            "preprocessor": preprocessor,
            "model": model,
            "raw_feature_names": ml_pipeline.raw_feature_columns(frame),
            "output_feature_names": preprocessor.get_feature_names_out(),
            "selected_model_name": "DummyClassifier",
            "selection_rationale": "test",
            "classification_threshold": 0.8,
            "positive_class": 1,
            "model_parameters": {"strategy": "most_frequent"},
            "cv_configuration": {"n_splits": 5},
            "random_seed": 42,
        }

        _, probabilities, matrix, *_ = metrics.evaluate_test_dataframe(
            bundle,
            frame,
        )
        self.assertTrue(np.all(probabilities >= 0.0))
        self.assertEqual(matrix.sum(), 2)

    def test_temporary_output_cleanup_when_json_generation_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics_path = root / "test_metrics.json"
            report_path = root / "test_report.md"
            confusion_path = root / "confusion_matrix.png"
            fig, _ = plt.subplots()

            with patch.object(
                metrics.json,
                "loads",
                side_effect=ValueError("synthetic JSON failure"),
            ):
                with self.assertRaisesRegex(ValueError, "JSON failure"):
                    metrics.stage_evaluation_outputs(
                        metrics_path,
                        report_path,
                        confusion_path,
                        "not valid json",
                        "# report",
                        fig,
                    )
            plt.close(fig)

            self.assertFalse(metrics_path.exists())
            self.assertFalse(report_path.exists())
            self.assertFalse(confusion_path.exists())
            self.assertEqual(list(root.glob(".*.tmp")), [])
            self.assertEqual(list(root.glob(".*.backup")), [])

    def test_output_rollback_preserves_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics_path = root / "test_metrics.json"
            report_path = root / "test_report.md"
            confusion_path = root / "confusion_matrix.png"
            metrics_path.write_bytes(b"existing metrics")
            report_path.write_bytes(b"existing report")
            confusion_path.write_bytes(b"existing confusion")
            fig, _ = plt.subplots()

            real_replace = os.replace

            def fail_confusion(source, destination):
                if Path(destination) == confusion_path:
                    raise OSError("synthetic confusion replacement failure")
                return real_replace(source, destination)

            with patch.object(metrics.os, "replace", side_effect=fail_confusion):
                with self.assertRaisesRegex(OSError, "replacement failure"):
                    metrics.stage_evaluation_outputs(
                        metrics_path,
                        report_path,
                        confusion_path,
                        '{"valid": true}\n',
                        "# report",
                        fig,
                    )
            plt.close(fig)

            self.assertEqual(metrics_path.read_bytes(), b"existing metrics")
            self.assertEqual(report_path.read_bytes(), b"existing report")
            self.assertEqual(confusion_path.read_bytes(), b"existing confusion")
            self.assertEqual(list(root.glob(".*.tmp")), [])
            self.assertEqual(list(root.glob(".*.backup")), [])


class WorkflowSafeguardTests(unittest.TestCase):
    def test_metrics_guard_checks_all_outputs_before_loading(self) -> None:
        for name in ("test_metrics.json", "test_report.md", "confusion_matrix.png"):
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    reports = root / "reports"
                    reports.mkdir()
                    (reports / name).write_text("existing", encoding="utf-8")

                    with patch.object(metrics, "project_root", return_value=root), patch(
                        "metrics.parse_args",
                        return_value=__import__("argparse").Namespace(
                            force=False,
                            candidate="a",
                            bundle=None,
                            metrics_output=None,
                            report_output=None,
                            confusion_output=None,
                        ),
                    ), patch.object(
                        metrics,
                        "load_bundle",
                        side_effect=AssertionError("bundle must not be loaded"),
                    ):
                        result = metrics.main()

                    self.assertEqual(result, 3)

    def test_training_official_output_guard_cannot_be_bypassed_by_force(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir()
            (reports / "test_metrics.json").write_text("existing", encoding="utf-8")

            with patch.object(
                train_model_module,
                "project_root",
                return_value=root,
            ), patch.object(
                train_model_module,
                "parse_args",
                return_value=argparse.Namespace(force=True, candidate="a"),
            ), patch.object(
                train_model_module.pd,
                "read_csv",
                side_effect=AssertionError("training CSV must not be read"),
            ):
                result = train_model_module.main()
            self.assertEqual(result, 3)

    def test_training_outputs_require_force(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "artifacts"
            reports = root / "reports"
            artifacts.mkdir()
            reports.mkdir()
            (artifacts / "phase_b_pipeline.joblib").write_bytes(b"existing")

            with patch.object(
                train_model_module,
                "project_root",
                return_value=root,
            ), patch.object(
                train_model_module,
                "parse_args",
                return_value=argparse.Namespace(force=False, candidate="a"),
            ), patch.object(
                train_model_module.pd,
                "read_csv",
                side_effect=AssertionError("training CSV must not be read"),
            ):
                result = train_model_module.main()
            self.assertEqual(result, 3)


if __name__ == "__main__":
    unittest.main()
