"""Preprocessor for the UNSW-NB15 cyber-threat detection pipeline.

Fit/transform order (documented and followed exactly):
    clean -> impute -> engineer -> encode -> scale

fit() must only ever receive the TRAINING portion.
Validation, test and inference data go through transform() only.
In Phase B, the train/validation split must happen BEFORE fit(), and
fit() only on the training portion.

Column rules:
    - Column names are stripped of whitespace.
    - Never-feature columns: label, attack_cat, id (and whitespace
      variants). These are never used as model features.
    - fit() requires a 'label' column and raises ValueError if it is
      missing or contains values other than 0 and 1. Label is used only
      for this validation, never as a feature.
    - At fit, feature_columns_ records the raw feature columns.
    - transform() works WITHOUT label/attack_cat/id present, raises a
      clear ValueError naming any missing required feature column,
      ignores extra columns with a logged warning, and does not mutate
      its input. Output columns are in the fixed training order.

Numeric vs categorical:
    - numeric  = pd.api.types.is_numeric_dtype
    - categorical = ALL other feature columns (pandas 3.x safe, not
      dtype == object).

Imputation (fit on training only, reused for validation/test/inference):
    - numeric  -> median
    - categorical -> most_frequent

Engineering (after impute, before encode), only when the source column
exists in training:
    proto_freq        : training value_counts map on proto; unseen -> 0
    is_rare_proto     : proto_freq < 10   (absolute count threshold from TRAINING only)
    service_freq      : training value_counts map on service; unseen -> 0
    is_unknown_service: service == 'unknown'
    dur_log           : np.log1p(dur)
    is_long_conn      : dur > 60
    is_rejected       : state == 'REJ'
    is_reset          : state.str.contains('RST', na=False)

Encode: one OrdinalEncoder per categorical column, fit on training only,
handle_unknown='use_encoded_value', unknown_value=-1.

Scale: one MinMaxScaler fit on training for numeric columns plus
proto_freq, service_freq and dur_log only. Binary flags and encoded
categoricals are NOT scaled. Out-of-range values are NOT clipped at
transform time.

API: fit, transform, fit_transform, save(path), load(path),
get_feature_names_out(). Save/load via joblib of the whole fitted object.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

logger = logging.getLogger(__name__)

NEVER_FEATURE_COLUMNS = {"label", "attack_cat", "id"}
LABEL_VALUES = {0, 1}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    return df


def _exclude_set() -> set:
    return {e.lower() for e in NEVER_FEATURE_COLUMNS}


class Preprocessor:
    def __init__(self) -> None:
        self.label_column: str = "label"
        self._reset()

    def _reset(self) -> None:
        self.feature_columns_: Optional[List[str]] = None
        self.numeric_cols_: List[str] = []
        self.categorical_cols_: List[str] = []
        self.numeric_imputer: Optional[SimpleImputer] = None
        self.categorical_imputer: Optional[SimpleImputer] = None
        self.encoders: Dict[str, OrdinalEncoder] = {}
        self.scaler: Optional[MinMaxScaler] = None
        self.proto_freq_map: Optional[pd.Series] = None
        self.service_freq_map: Optional[pd.Series] = None
        self.cols_to_scale_: List[str] = []
        self.output_columns_: List[str] = []
        self.engineered_enabled = {
            k: False
            for k in [
                "proto_freq",
                "is_rare_proto",
                "service_freq",
                "is_unknown_service",
                "dur_log",
                "is_long_conn",
                "is_rejected",
                "is_reset",
            ]
        }
        self._fitted = False

    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        exclude = _exclude_set()
        return [c for c in df.columns if c.strip().lower() not in exclude]

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self._reset()
        df = _normalize_columns(df)

        if self.label_column not in df.columns:
            raise ValueError(
                f"fit() requires a '{self.label_column}' column; none found"
            )
        labels = df[self.label_column].dropna()
        if len(labels) == 0:
            raise ValueError("fit() label column is entirely missing")
        if not labels.isin(LABEL_VALUES).all():
            bad = sorted(set(labels.tolist()) - LABEL_VALUES)
            raise ValueError(
                "fit() label must contain only 0 and 1; "
                f"found invalid values: {bad}"
            )

        feature_cols = self._get_feature_columns(df)
        if not feature_cols:
            raise ValueError("fit() found no feature columns to train on")
        self.feature_columns_ = list(feature_cols)

        self.numeric_cols_ = [
            c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])
        ]
        self.categorical_cols_ = [
            c for c in feature_cols if c not in self.numeric_cols_
        ]

        entirely_nan = [c for c in feature_cols if df[c].isna().all()]
        if entirely_nan:
            raise ValueError(
                "fit() feature column(s) entirely NaN in training: "
                + ", ".join(entirely_nan)
            )

        # Working copy: impute -> engineer -> encode -> scale
        work = df[feature_cols].copy()

        # ---- impute (fit on training only) ----
        self.numeric_imputer = SimpleImputer(strategy="median")
        if self.numeric_cols_:
            work[self.numeric_cols_] = self.numeric_imputer.fit_transform(
                work[self.numeric_cols_]
            )
        self.categorical_imputer = SimpleImputer(strategy="most_frequent")
        if self.categorical_cols_:
            work[self.categorical_cols_] = self.categorical_imputer.fit_transform(
                work[self.categorical_cols_]
            )

        # ---- engineer (after impute, before encode) ----
        work = self._engineer_fit_transform(work)

        # ---- encode (one OrdinalEncoder per categorical column) ----
        for col in self.categorical_cols_:
            enc = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            )
            enc.fit(work[[col]])
            self.encoders[col] = enc
            work[col] = enc.transform(work[[col]]).ravel()

        # ---- scale ----
        engineered_numeric = [
            c
            for c in ["proto_freq", "service_freq", "dur_log"]
            if self.engineered_enabled[c]
        ]
        self.cols_to_scale_ = list(self.numeric_cols_) + engineered_numeric
        self.output_columns_ = list(self.cols_to_scale_) + [
            c for c in work.columns if c not in self.cols_to_scale_
        ]

        self.scaler = MinMaxScaler()
        if self.cols_to_scale_:
            work[self.cols_to_scale_] = self.scaler.fit_transform(
                work[self.cols_to_scale_]
            )

        work = work[self.output_columns_]

        self._fitted = True
        logger.info(
            "Preprocessor fit complete: %d features, %d scaled, "
            "%d categorical encoded, engineered enabled: %s",
            len(self.feature_columns_),
            len(self.cols_to_scale_),
            len(self.categorical_cols_),
            {k: v for k, v in self.engineered_enabled.items() if v},
        )
        return self

    def _engineer_fit_transform(self, work: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features using training-only learned maps."""
        df = work.copy()

        if "proto" in df.columns:
            self.engineered_enabled["proto_freq"] = True
            self.engineered_enabled["is_rare_proto"] = True
            self.proto_freq_map = df["proto"].value_counts()
            df["proto_freq"] = (
                df["proto"].map(self.proto_freq_map).fillna(0).astype(float)
            )
            df["is_rare_proto"] = (df["proto_freq"] < 10).astype(int)

        if "service" in df.columns:
            self.engineered_enabled["service_freq"] = True
            self.engineered_enabled["is_unknown_service"] = True
            # NOTE: is_unknown_service is constant (all 0) in the current
            # UNSW-NB15 training data because the service value 'unknown'
            # does not occur there. It is retained for schema compatibility
            # and future/inference data. STEP 0 confirmed: no 'unknown' in
            # train service column.
            self.service_freq_map = df["service"].value_counts()
            df["service_freq"] = (
                df["service"].map(self.service_freq_map).fillna(0).astype(float)
            )
            df["is_unknown_service"] = (df["service"] == "unknown").astype(int)

        if "dur" in df.columns:
            self.engineered_enabled["dur_log"] = True
            self.engineered_enabled["is_long_conn"] = True
            # NOTE: is_long_conn is constant (all 0) in the current
            # UNSW-NB15 training data because no training connection has
            # dur > 60. It is retained for schema compatibility and
            # future/inference data. STEP 0 confirmed: is_long_conn constant.
            dur = df["dur"].astype(float)
            n_negative = int((dur < 0).sum())
            if n_negative:
                logger.warning(
                    "Fitting: clipped %d negative dur values to 0 before log1p",
                    n_negative,
                )
                dur = dur.clip(lower=0)
            df["dur_log"] = np.log1p(dur)
            df["is_long_conn"] = (df["dur"] > 60).astype(int)

        if "state" in df.columns:
            self.engineered_enabled["is_rejected"] = True
            self.engineered_enabled["is_reset"] = True
            # NOTE: is_rejected is constant (all 0) in the current
            # UNSW-NB15 training data because the state value 'REJ' does
            # not occur there. It is retained for schema compatibility and
            # future/inference data. STEP 0 confirmed: no 'REJ' in train
            # state column.
            df["is_rejected"] = (df["state"] == "REJ").astype(int)
            df["is_reset"] = df["state"].str.contains("RST", na=False).astype(int)

        return df

    def _engineer_transform(self, work: pd.DataFrame) -> pd.DataFrame:
        df = work.copy()

        if self.engineered_enabled["proto_freq"] and "proto" in df.columns:
            df["proto_freq"] = (
                df["proto"].map(self.proto_freq_map).fillna(0).astype(float)
            )
            df["is_rare_proto"] = (df["proto_freq"] < 10).astype(int)

        if self.engineered_enabled["service_freq"] and "service" in df.columns:
            df["service_freq"] = (
                df["service"].map(self.service_freq_map).fillna(0).astype(float)
            )
            df["is_unknown_service"] = (df["service"] == "unknown").astype(int)

        if self.engineered_enabled["dur_log"] and "dur" in df.columns:
            dur = df["dur"].astype(float)
            n_negative = int((dur < 0).sum())
            if n_negative:
                logger.warning(
                    "Transform: clipped %d negative dur values to 0 before log1p",
                    n_negative,
                )
                dur = dur.clip(lower=0)
            df["dur_log"] = np.log1p(dur)
            df["is_long_conn"] = (df["dur"] > 60).astype(int)

        if self.engineered_enabled["is_rejected"] and "state" in df.columns:
            df["is_rejected"] = (df["state"] == "REJ").astype(int)

        if self.engineered_enabled["is_reset"] and "state" in df.columns:
            df["is_reset"] = df["state"].str.contains("RST", na=False).astype(int)

        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise ValueError("Preprocessor has not been fitted yet. Call fit() first.")
        df = _normalize_columns(df)

        missing = [c for c in self.feature_columns_ if c not in df.columns]
        if missing:
            raise ValueError(
                "transform() missing required feature column(s): "
                + ", ".join(missing)
            )

        extra = [
            c
            for c in df.columns
            if c not in self.feature_columns_
            and c.strip().lower() not in _exclude_set()
        ]
        if extra:
            logger.warning(
                "transform() ignoring extra columns: %s", ", ".join(extra)
            )

        work = df[self.feature_columns_].copy()

        # Impute (reuse fitted imputers)
        if self.numeric_cols_ and self.numeric_imputer is not None:
            work[self.numeric_cols_] = self.numeric_imputer.transform(
                work[self.numeric_cols_]
            )
        if self.categorical_cols_ and self.categorical_imputer is not None:
            work[self.categorical_cols_] = self.categorical_imputer.transform(
                work[self.categorical_cols_]
            )

        # Engineer
        work = self._engineer_transform(work)

        # Encode
        for col in self.categorical_cols_:
            work[col] = self.encoders[col].transform(work[[col]]).ravel()

        # Scale (no clipping of out-of-range values)
        if self.cols_to_scale_ and self.scaler is not None:
            work[self.cols_to_scale_] = self.scaler.transform(
                work[self.cols_to_scale_]
            )

        for c in self.output_columns_:
            if c not in work.columns:
                work[c] = 0

        return work[self.output_columns_]

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def save(self, path: str) -> None:
        if not self._fitted:
            raise ValueError("Cannot save an unfitted Preprocessor.")
        joblib.dump(self, path)
        logger.info("Preprocessor saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "Preprocessor":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise ValueError(f"Loaded object is not a {cls.__name__}")
        if not obj._fitted:
            raise ValueError("Loaded Preprocessor is not fitted.")
        logger.info("Preprocessor loaded from %s", path)
        return obj

    def get_feature_names_out(self) -> List[str]:
        if not self._fitted:
            raise ValueError("Preprocessor has not been fitted yet.")
        return list(self.output_columns_)