from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from preprocessor import Preprocessor


LOGGER = logging.getLogger(__name__)
SEED = 42
N_SPLITS = 5
NEVER_FEATURE_COLUMNS = {"id", "label", "attack_cat"}
SIMPLICITY_ORDER = [
    "DummyClassifier",
    "DecisionTreeClassifier",
    "RandomForestClassifier",
    "HistGradientBoostingClassifier",
]


def project_root() -> Path:
    """Return the project directory independent of the current working directory."""
    return Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit_hash(project_dir: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(project_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _canonical_value(value: object) -> object:
    if value is None:
        return "__MISSING__"
    try:
        if bool(pd.isna(value)):
            return "__MISSING__"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            return "__MISSING__"
        if number == 0:
            number = 0.0
        return number
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return str(value)


def raw_feature_columns(df: pd.DataFrame) -> List[str]:
    normalized = [str(column).strip() for column in df.columns]
    duplicate_names = sorted(
        name for name in set(normalized)
        if normalized.count(name) > 1
    )
    if duplicate_names:
        raise ValueError(
            "Column-name collision after stripping whitespace: "
            + ", ".join(duplicate_names)
        )
    excluded = {name.lower() for name in NEVER_FEATURE_COLUMNS}
    return [column for column in normalized if column.lower() not in excluded]


def build_feature_groups(df: pd.DataFrame) -> pd.Series:
    """Build canonical feature-hash groups without mutating the input frame."""
    normalized_df = df.copy()
    normalized_df.columns = [str(column).strip() for column in df.columns]
    feature_columns = raw_feature_columns(normalized_df)
    if not feature_columns:
        raise ValueError("Cannot build feature groups: no raw feature columns found")

    def hash_row(row: pd.Series) -> str:
        canonical = {
            column: _canonical_value(row[column])
            for column in feature_columns
        }
        payload = json.dumps(
            canonical,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    return normalized_df[feature_columns].apply(hash_row, axis=1)


def validate_binary_training_data(df: pd.DataFrame) -> None:
    if "label" not in df.columns:
        raise ValueError("Training data is missing the required 'label' column")
    if df["label"].isna().any():
        raise ValueError("Training data contains missing labels")
    labels = df["label"]
    if labels.empty:
        raise ValueError("Training data has no binary labels")
    if not labels.isin([0, 1]).all():
        bad_values = sorted(set(labels.tolist()) - {0, 1})
        raise ValueError(f"Training labels must be binary 0/1; found {bad_values}")


def validate_binary_evaluation_data(df: pd.DataFrame) -> np.ndarray:
    if "label" not in df.columns:
        raise ValueError("Evaluation data is missing the required 'label' column")
    if df["label"].isna().any():
        raise ValueError("Evaluation data contains missing labels")

    labels = df["label"]
    if not labels.isin([0, 1]).all():
        bad_values = sorted(set(labels.tolist()) - {0, 1})
        raise ValueError(
            f"Evaluation labels must be binary 0/1; found {bad_values}"
        )

    values = set(labels.astype(int).tolist())
    if values != {0, 1}:
        raise ValueError(
            "Evaluation data must contain both binary classes 0 and 1"
        )
    return labels.to_numpy(dtype=int)


def validate_classification_threshold(value: object) -> float:
    if isinstance(value, bool):
        raise ValueError("classification_threshold must be numeric")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError("classification_threshold must be numeric")
    threshold = float(value)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError("classification_threshold must be between 0 and 1")
    return threshold


def fixed_model_factories() -> Mapping[str, object]:
    return {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=10,
            random_state=SEED,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=100,
            random_state=SEED,
            n_jobs=-1,
        ),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            max_iter=100,
            early_stopping=False,
            random_state=SEED,
        ),
    }


def model_parameters() -> Dict[str, object]:
    return {
        name: json_safe_parameters(estimator.get_params(deep=True))
        for name, estimator in fixed_model_factories().items()
    }


def json_safe_parameters(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): json_safe_parameters(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe_parameters(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def attack_probability(model: ClassifierMixin, features: pd.DataFrame) -> np.ndarray:
    """Return validated probability estimates for positive class 1."""
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must provide predict_proba; decision scores are not probabilities")
    if not hasattr(model, "classes_"):
        raise ValueError("Model is missing classes_; fit the model before probability inference")

    classes = np.asarray(model.classes_)
    if classes.ndim != 1:
        raise ValueError("Model classes_ must be a one-dimensional array")
    positive_matches = np.flatnonzero(classes == 1)
    if positive_matches.size != 1:
        raise ValueError("Model has no positive class label=1")

    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if probabilities.ndim != 2:
        raise ValueError("predict_proba must return a two-dimensional array")
    if probabilities.shape[0] != len(features):
        raise ValueError(
            "predict_proba row count does not match the feature row count"
        )
    if probabilities.shape[1] != len(classes):
        raise ValueError(
            "predict_proba class-column count does not match model classes_"
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("predict_proba returned non-finite probabilities")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("predict_proba returned values outside [0, 1]")

    return probabilities[:, int(positive_matches[0])]


def binary_scores(
    model: ClassifierMixin,
    features: pd.DataFrame,
    actual: np.ndarray,
) -> Dict[str, float]:
    probabilities = attack_probability(model, features)
    predicted = np.asarray(model.predict(features), dtype=int)
    actual = np.asarray(actual, dtype=int)

    return {
        "average_precision": float(
            average_precision_score(actual, probabilities)
        ),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "attack_precision": float(
            precision_score(actual, predicted, pos_label=1, zero_division=0)
        ),
        "attack_recall": float(
            recall_score(actual, predicted, pos_label=1, zero_division=0)
        ),
        "attack_f1": float(
            f1_score(actual, predicted, pos_label=1, zero_division=0)
        ),
        "accuracy": float(accuracy_score(actual, predicted)),
    }


def summarize_folds(fold_scores: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    if not fold_scores:
        raise ValueError("Cannot summarize empty fold scores")
    summary: Dict[str, Dict[str, float]] = {}
    for metric in fold_scores[0]:
        values = np.asarray([fold[metric] for fold in fold_scores], dtype=float)
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }
    return summary


def select_model(score_summaries: Mapping[str, Dict[str, Dict[str, float]]]) -> Tuple[str, str]:
    if not score_summaries:
        raise ValueError("Cannot select a model from empty summaries")
    unsupported = [
        name for name in score_summaries
        if name not in SIMPLICITY_ORDER
    ]
    if unsupported:
        raise ValueError(
            "Unsupported model name(s): " + ", ".join(sorted(unsupported))
        )
    best_ap = max(
        summary["average_precision"]["mean"]
        for summary in score_summaries.values()
    )
    eligible = [
        name
        for name, summary in score_summaries.items()
        if summary["average_precision"]["mean"] >= best_ap - 0.002
    ]
    selected = min(
        eligible,
        key=lambda name: SIMPLICITY_ORDER.index(name),
    )
    rationale = (
        f"Best mean AP was {best_ap:.6f}. "
        f"Models within 0.002 were: {', '.join(eligible)}. "
        f"The simplest eligible model is {selected}."
    )
    return selected, rationale


def cross_validate(
    training_df: pd.DataFrame,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, Dict[str, float]]], List[Dict[str, object]]]:
    """Run the fixed grouped five-fold candidate comparison."""
    validate_binary_training_data(training_df)
    training_df = training_df.copy()
    training_df.columns = training_df.columns.str.strip()
    validate_binary_training_data(training_df)

    groups = build_feature_groups(training_df)
    labels = training_df["label"].to_numpy(dtype=int)
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    fold_records: List[Dict[str, object]] = []
    model_folds: Dict[str, List[Dict[str, float]]] = {
        name: [] for name in fixed_model_factories()
    }

    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(training_df, labels, groups),
        start=1,
    ):
        train_groups = set(groups.iloc[train_indices].tolist())
        validation_groups = set(groups.iloc[validation_indices].tolist())
        shared_count = len(train_groups.intersection(validation_groups))
        if shared_count != 0:
            raise RuntimeError(
                f"Fold {fold_number} has {shared_count} shared feature hash groups"
            )

        fold_train = training_df.iloc[train_indices].copy()
        fold_validation = training_df.iloc[validation_indices].copy()
        fold_train_labels = fold_train["label"].to_numpy(dtype=int)
        fold_validation_labels = fold_validation["label"].to_numpy(dtype=int)
        if set(fold_train_labels.tolist()) != {0, 1}:
            raise RuntimeError(
                f"Fold {fold_number} training partition does not contain both labels"
            )
        if set(fold_validation_labels.tolist()) != {0, 1}:
            raise RuntimeError(
                f"Fold {fold_number} validation partition does not contain both labels"
            )
        preprocessor = Preprocessor()
        preprocessor.fit(fold_train)
        fold_train_features = preprocessor.transform(fold_train)
        fold_validation_features = preprocessor.transform(fold_validation)

        train_labels = fold_train["label"].to_numpy(dtype=int)
        validation_labels = fold_validation["label"].to_numpy(dtype=int)

        fold_record: Dict[str, object] = {
            "fold": fold_number,
            "train_rows": int(len(fold_train)),
            "validation_rows": int(len(fold_validation)),
            "train_class_counts": {
                "0": int((train_labels == 0).sum()),
                "1": int((train_labels == 1).sum()),
            },
            "validation_class_counts": {
                "0": int((validation_labels == 0).sum()),
                "1": int((validation_labels == 1).sum()),
            },
            "shared_group_count": shared_count,
            "models": {},
        }

        for model_name, estimator in fixed_model_factories().items():
            fold_model = clone(estimator)
            fold_model.fit(fold_train_features, train_labels)
            scores = binary_scores(
                fold_model,
                fold_validation_features,
                validation_labels,
            )
            model_folds[model_name].append(scores)
            fold_record["models"][model_name] = scores

        fold_records.append(fold_record)
        LOGGER.info(
            "Fold %d: train=%d validation=%d shared_groups=%d",
            fold_number,
            len(fold_train),
            len(fold_validation),
            shared_count,
        )

    summaries = {
        model_name: summarize_folds(folds)
        for model_name, folds in model_folds.items()
    }
    return {
        "n_splits": N_SPLITS,
        "shuffle": True,
        "random_state": SEED,
        "stratify": ["label"],
        "group_source": "SHA-256 of canonical raw feature columns excluding id, label, attack_cat",
        "unique_group_count": int(groups.nunique()),
    }, summaries, fold_records


def save_bundle(
    output_path: Path,
    preprocessor: Preprocessor,
    model: ClassifierMixin,
    training_df: pd.DataFrame,
    selected_model_name: str,
    selection_rationale: str,
    cv_configuration: Mapping[str, object],
) -> Dict[str, object]:
    """Validate and atomically save one trusted model/preprocessor bundle."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_names = raw_feature_columns(training_df)
    bundle = {
        "bundle_format": "phase-b-v1",
        "preprocessor": preprocessor,
        "model": model,
        "raw_feature_names": feature_names,
        "output_feature_names": preprocessor.get_feature_names_out(),
        "selected_model_name": selected_model_name,
        "selection_rationale": selection_rationale,
        "classification_threshold": 0.5,
        "positive_class": 1,
        "model_parameters": model_parameters(),
        "selected_model_class": type(model).__name__,
        "selected_model_parameters": json_safe_parameters(model.get_params(deep=True)),
        "cv_configuration": dict(cv_configuration),
        "random_seed": SEED,
    }
    validate_bundle(bundle)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        joblib.dump(bundle, temporary_path)
        os.replace(temporary_path, output_path)
        temporary_path = None
    except Exception:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return bundle


def load_bundle(bundle_path: Path) -> Dict[str, object]:
    """Load and structurally validate a saved Phase B bundle."""
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Trained bundle not found: {bundle_path}")
    try:
        bundle = joblib.load(bundle_path)
    except Exception as exc:
        raise ValueError(f"Unable to load trained bundle: {bundle_path}") from exc
    if not isinstance(bundle, dict):
        raise ValueError("Trained bundle must contain a dictionary")
    validate_bundle(bundle)
    return bundle


def validate_bundle(bundle: Mapping[str, object]) -> None:
    required = {
        "preprocessor",
        "model",
        "raw_feature_names",
        "output_feature_names",
        "selected_model_name",
        "classification_threshold",
        "positive_class",
        "bundle_format",
        "model_parameters",
        "cv_configuration",
        "random_seed",
    }
    missing = required.difference(bundle)
    if missing:
        raise ValueError(
            f"Invalid trained bundle; missing keys: {', '.join(sorted(missing))}"
        )
    if not isinstance(bundle["preprocessor"], Preprocessor):
        raise ValueError("Bundle preprocessor is not an instance of Preprocessor")
    preprocessor = bundle["preprocessor"]
    if not getattr(preprocessor, "_fitted", False):
        raise ValueError("Bundle preprocessor is not fitted")
    if not isinstance(bundle["model"], ClassifierMixin):
        raise ValueError("Bundle model is not a fitted sklearn classifier")
    if not hasattr(bundle["model"], "predict") or not hasattr(
        bundle["model"], "predict_proba"
    ):
        raise ValueError("Bundle model must support predict and predict_proba")
    if not hasattr(bundle["model"], "classes_"):
        raise ValueError("Bundle model is not fitted")
    if 1 not in list(bundle["model"].classes_):
        raise ValueError("Bundle model does not contain positive class label 1")
    if not hasattr(bundle["model"], "n_features_in_"):
        raise ValueError("Bundle model is missing n_features_in_")

    threshold = validate_classification_threshold(
        bundle["classification_threshold"]
    )
    if threshold != float(bundle["classification_threshold"]):
        raise ValueError("Invalid classification threshold")
    if bundle["positive_class"] != 1:
        raise ValueError("Bundle positive class must be 1")

    raw_features = bundle["raw_feature_names"]
    output_features = bundle["output_feature_names"]
    if not isinstance(raw_features, list) or not all(
        isinstance(name, str) for name in raw_features
    ):
        raise ValueError("Bundle raw_feature_names must be a list of strings")
    if not isinstance(output_features, list) or not all(
        isinstance(name, str) for name in output_features
    ):
        raise ValueError("Bundle output_feature_names must be a list of strings")
    if not isinstance(bundle["selected_model_name"], str):
        raise ValueError("Bundle selected_model_name must be a string")
    if bundle["selected_model_name"] not in SIMPLICITY_ORDER:
        raise ValueError("Bundle selected_model_name is not a supported model")
    if type(bundle["model"]).__name__ != bundle["selected_model_name"]:
        raise ValueError("Bundle model type does not match selected_model_name")
    if bundle["bundle_format"] != "phase-b-v1":
        raise ValueError("Unsupported Phase B bundle format")
    if bundle["random_seed"] != SEED:
        raise ValueError("Bundle random seed does not match Phase B configuration")

    if not isinstance(bundle["model_parameters"], dict):
        raise ValueError("Bundle model_parameters must be a dictionary")
    if not isinstance(bundle["cv_configuration"], dict):
        raise ValueError("Bundle cv_configuration must be a dictionary")
    if not isinstance(bundle["selection_rationale"], str):
        raise ValueError("Bundle selection_rationale must be a string")
    if isinstance(bundle["random_seed"], bool) or not isinstance(
        bundle["random_seed"], int
    ):
        raise ValueError("Bundle random_seed must be an integer")

    if "selected_model_class" in bundle:
        if not isinstance(bundle["selected_model_class"], str):
            raise ValueError("Bundle selected_model_class must be a string")
        if bundle["selected_model_class"] != type(bundle["model"]).__name__:
            raise ValueError("Bundle selected_model_class does not match fitted model")
    if "selected_model_parameters" in bundle:
        if not isinstance(bundle["selected_model_parameters"], dict):
            raise ValueError("Bundle selected_model_parameters must be a dictionary")
        actual_parameters = json_safe_parameters(
            bundle["model"].get_params(deep=True)
        )
        if bundle["selected_model_parameters"] != actual_parameters:
            raise ValueError(
                "Bundle selected_model_parameters do not match fitted model"
            )

    if list(preprocessor.feature_columns_) != raw_features:
        raise ValueError("Bundle raw_feature_names do not match fitted Preprocessor")
    if preprocessor.get_feature_names_out() != output_features:
        raise ValueError("Bundle output_feature_names do not match fitted Preprocessor")
    if int(bundle["model"].n_features_in_) != len(output_features):
        raise ValueError(
            "Bundle model n_features_in_ does not match preprocessor output features"
        )


def environment_versions() -> Dict[str, str]:
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }


def class_distribution(labels: Iterable[object]) -> Dict[str, int]:
    values = pd.Series(list(labels), dtype="int64")
    return {
        "0": int((values == 0).sum()),
        "1": int((values == 1).sum()),
    }
