"""Phase A smoke checks.

Runs data-cleant.py first, then validates the Preprocessor.
All temporary artifacts go to a tempfile directory (never inside the repo).
Prints PASS/FAIL with real values; exits non-zero on any failure.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

ROOT = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_TRAIN = os.path.join(ROOT, "archive", "UNSW_NB15_training-set.csv")
ORIGINAL_TEST = os.path.join(ROOT, "archive", "UNSW_NB15_testing-set.csv")
TRAIN_CLEANED = os.path.join(ROOT, "archive", "UNSW_NB15_train_cleaned.csv")
TEST_CLEANED = os.path.join(ROOT, "archive", "UNSW_NB15_test_cleaned.csv")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


results = []


def check(name: str, cond, detail: str = "") -> None:
    results.append((name, bool(cond), str(detail)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}".strip())


def main() -> int:
    tmpdir = tempfile.mkdtemp(prefix="phase_a_smoke_")
    try:
        # ---- 1. SHA-256 of originals before + original row counts ----
        tr_sha_before = sha256(ORIGINAL_TRAIN)
        te_sha_before = sha256(ORIGINAL_TEST)

        tr0 = pd.read_csv(ORIGINAL_TRAIN)
        tr0.columns = tr0.columns.str.strip()
        te0 = pd.read_csv(ORIGINAL_TEST)
        te0.columns = te0.columns.str.strip()

        print(f"Original train rows = {len(tr0)} (expected 175341)")
        print(f"Original test rows  = {len(te0)} (expected 82332)")
        check("train row count", len(tr0) == 175341, f"(got {len(tr0)})")
        check("test row count", len(te0) == 82332, f"(got {len(te0)})")

        # ---- run data-cleant.py ----
        res = subprocess.run(
            [sys.executable, "data-cleant.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        print(res.stdout)
        if res.returncode != 0:
            print("data-cleant.py stderr:", res.stderr)
            check("data-cleant.py ran", False, res.stderr[:400])
            return 1
        check("data-cleant.py ran", True)

        # original CSVs unchanged
        check("train CSV unchanged (SHA-256)", sha256(ORIGINAL_TRAIN) == tr_sha_before)
        check("test CSV unchanged (SHA-256)", sha256(ORIGINAL_TEST) == te_sha_before)

        # ---- load cleaned derived files ----
        tr = pd.read_csv(TRAIN_CLEANED)
        tr.columns = tr.columns.str.strip()
        te = pd.read_csv(TEST_CLEANED)
        te.columns = te.columns.str.strip()

        sys.path.insert(0, ROOT)
        from preprocessor import Preprocessor  # noqa: E402

        # ---- 2. Fit on train_cleaned, transform test_cleaned ----
        pre = Preprocessor()
        pre.fit(tr)
        X_train = pre.transform(tr)
        X_test = pre.transform(te)

        check("fit/transform ran without error", True)
        check("train transform has no NaN", not X_train.isna().any().any())
        check("test transform has no NaN", not X_test.isna().any().any())
        num_tr = X_train.select_dtypes(include=[np.number])
        num_te = X_test.select_dtypes(include=[np.number])
        check("train transform has no inf", not np.isinf(num_tr).any().any())
        check("test transform has no inf", not np.isinf(num_te).any().any())
        check(
            "train & test output columns identical",
            list(X_train.columns) == list(X_test.columns),
            f"(train cols={list(X_train.columns)})",
        )

        # ---- 3. Save/load round trip ----
        save_path = os.path.join(tmpdir, "preprocessor.joblib")
        pre.save(save_path)
        pre2 = Preprocessor.load(save_path)
        X_test2 = pre2.transform(te)
        try:
            assert_frame_equal(X_test, X_test2)
            check("save/load round trip transform equal", True)
        except AssertionError as exc:
            check("save/load round trip transform equal", False, str(exc)[:300])
        check(
            "scaler data_min_ equal after load",
            pre.scaler is not None
            and pre2.scaler is not None
            and np.array_equal(pre.scaler.data_min_, pre2.scaler.data_min_),
        )

        # ---- 4. len(test_cleaned) == len(original test) - missing label rows ----
        missing_label = int(te0["label"].isna().sum())
        check(
            "test row count preserved",
            len(te) == len(te0) - missing_label,
            f"(clean={len(te)} original={len(te0)} missing_label={missing_label})",
        )

        # ---- Independent cleaning-policy checks (3e): recompute from original train CSV ----
        id_cols_check = [c for c in tr0.columns if c.strip().lower() == "id"]
        cols_except_id_attack_cat = [c for c in tr0.columns
                                     if c not in id_cols_check
                                     and c.strip().lower() != "attack_cat"]
        after_missing_label = tr0.dropna(subset=["label"])
        n_after_missing_label = len(after_missing_label)
        after_dedup = after_missing_label.drop_duplicates(
            subset=cols_except_id_attack_cat, keep="first"
        )
        n_after_dedup = len(after_dedup)
        feat_cols_check = [c for c in after_dedup.columns
                           if c not in id_cols_check
                           and c.strip().lower() not in ("label", "attack_cat")]
        group_info_check = after_dedup.groupby(feat_cols_check, sort=False).agg(
            n_labels=("label", "nunique"),
        ).reset_index()
        conflict_group_info_check = group_info_check[group_info_check["n_labels"] > 1]
        n_conflicting_groups_check = len(conflict_group_info_check)
        conflict_keys_check = conflict_group_info_check[feat_cols_check].copy()
        conflict_keys_check["_conflict"] = True
        after_conflict = after_dedup.merge(conflict_keys_check, on=feat_cols_check, how="left")
        n_rows_in_conflict_check = int(after_conflict["_conflict"].notna().sum())
        expected_train = after_conflict[after_conflict["_conflict"].isna()].drop(columns=["_conflict"])
        n_expected = len(expected_train)
        print(f"  independent recompute: after missing label drop={n_after_missing_label}")
        print(f"  independent recompute: after dedup={n_after_dedup}")
        print(f"  independent recompute: conflicting groups={n_conflicting_groups_check}, rows in conflict={n_rows_in_conflict_check}")
        print(f"  independent recompute: expected_train={n_expected}")
        check(
            "independent recompute: len(train_cleaned) == expected",
            len(tr) == n_expected,
            f"(cleaned={len(tr)} expected={n_expected})",
        )

        # ii. Assert train_cleaned has no two rows identical on all columns except id and attack_cat.
        dedup_check = tr[cols_except_id_attack_cat].duplicated(keep=False)
        check(
            "independent: train_cleaned no duplicate rows on cols except id/attack_cat",
            not dedup_check.any(),
        )

        # iii. Assert no feature group in train_cleaned has more than one distinct label.
        group_check = tr.groupby(feat_cols_check, sort=False)["label"].nunique()
        check(
            "independent: no feature group has conflicting labels",
            int((group_check > 1).sum()) == 0,
        )

        # iv. Assert set(train_cleaned["id"]) is a subset of the original train ids.
        check(
            "independent: train_cleaned ids subset of original train ids",
            set(tr["id"]).issubset(set(tr0["id"])),
        )

        # v. Print label value_counts for original train, train_cleaned, and official test.
        print(f"  label counts original train: {tr0['label'].value_counts().to_dict()}")
        print(f"  label counts train_cleaned: {tr['label'].value_counts().to_dict()}")
        print(f"  label counts official test: {te0['label'].value_counts(dropna=False).to_dict()}")

        # vi. Official test: assert test_cleaned equals original test minus missing-label rows.
        expected_test = te0.dropna(subset=["label"])
        try:
            assert_frame_equal(
                te.reset_index(drop=True),
                expected_test.reset_index(drop=True),
                check_exact=False,
                rtol=1e-12,
            )
            check("independent: test_cleaned == original test minus missing-label rows", True)
        except AssertionError as exc:
            check("independent: test_cleaned == original test minus missing-label rows", False, str(exc)[:300])
        check(
            "independent: len(test_cleaned) == 82332 - missing-label count",
            len(te) == 82332 - int(te0["label"].isna().sum()),
            f"(clean={len(te)} expected={82332 - int(te0['label'].isna().sum())})",
        )

        # ---- 5. Mutating test data does not change fitted Preprocessor state ----
        state_before = {
            "proto_freq_map": deepcopy(pre.proto_freq_map),
            "service_freq_map": deepcopy(pre.service_freq_map),
            "encoders": {k: deepcopy(v) for k, v in pre.encoders.items()},
            "scaler_data_min": (
                deepcopy(pre.scaler.data_min_) if pre.scaler is not None else None
            ),
            "scaler_data_max": (
                deepcopy(pre.scaler.data_max_) if pre.scaler is not None else None
            ),
            "numeric_imputer_statistics": (
                deepcopy(pre.numeric_imputer.statistics_)
                if pre.numeric_imputer is not None
                else None
            ),
            "categorical_imputer_statistics": (
                deepcopy(pre.categorical_imputer.statistics_)
                if pre.categorical_imputer is not None
                else None
            ),
            "feature_columns": list(pre.feature_columns_),
            "output_columns": list(pre.output_columns_),
            "cols_to_scale": list(pre.cols_to_scale_),
        }

        mutated = te.copy()
        # Choose columns ONLY from pre.numeric_cols_ (id is not a feature).
        feature_numeric = list(pre.numeric_cols_)
        eligible = [
            c
            for c in feature_numeric
            if c != "dur"
            and pre.scaler is not None
            and c in pre.cols_to_scale_
            and float(pre.scaler.data_max_[pre.cols_to_scale_.index(c)])
            > float(pre.scaler.data_min_[pre.cols_to_scale_.index(c)])
        ]
        check("need >=3 eligible columns", len(eligible) >= 3, f"(got {len(eligible)})")
        if len(eligible) < 3:
            colA = colB = colC = None
        else:
            colA, colB, colC = eligible[0], eligible[1], eligible[2]

        # Negative durations (must be clipped to 0 before log1p; no error/NaN/inf)
        if "dur" in mutated.columns:
            mutated.loc[0, "dur"] = -500.0
            mutated.loc[1, "dur"] = -1.0

        # Extreme positive values into every column of pre.numeric_cols_
        for c in feature_numeric:
            mutated.loc[2, c] = 1e12
        # Extreme negative (-1e12) into colC
        mutated.loc[3, colC] = -1e12
        # NaN in colA and colB
        mutated.loc[4, colA] = np.nan
        mutated.loc[5, colB] = np.nan

        # Unseen categorical values
        if "proto" in mutated.columns:
            mutated.loc[6, "proto"] = "UNSEEN_PROTO_XYZ"
        if "service" in mutated.columns:
            mutated.loc[7, "service"] = "UNSEEN_SERVICE_XYZ"
        if "state" in mutated.columns:
            mutated.loc[8, "state"] = "UNSEEN_STATE_XYZ"

        X_mutated = pre.transform(mutated)
        check("mutated transform ran without error", True)
        check("mutated transform has no NaN", not X_mutated.isna().any().any())
        num_out = X_mutated.select_dtypes(include=[np.number])
        check(
            "mutated transform has no +/-inf",
            not np.isinf(num_out.to_numpy()).any(),
        )

        # Imputation check: NaN cells are filled with training median, then scaled.
        for row_idx, col in [(4, colA), (5, colB)]:
            median = pre.numeric_imputer.statistics_[
                pre.numeric_cols_.index(col)
            ]
            i = pre.cols_to_scale_.index(col)
            expected = median * pre.scaler.scale_[i] + pre.scaler.min_[i]
            actual = float(X_mutated.loc[row_idx, col])
            print(
                f"  impute check: row={row_idx} col={col} "
                f"median={median} scale_i={pre.scaler.scale_[i]} "
                f"min_i={pre.scaler.min_[i]} expected={expected} actual={actual}"
            )
            check(
                f"imputed cell row={row_idx} col={col} is close to expected",
                np.isclose(actual, expected, atol=1e-9),
                f"(expected={expected} actual={actual})",
            )
            # 3d: fitted median must equal tr[col].median() from cleaned training CSV
            col_median = float(tr[col].median())
            check(
                f"impute median row={row_idx} col={col} == tr[col].median()",
                np.isclose(median, col_median, atol=1e-9),
                f"(fitted={median} tr[col].median()={col_median})",
            )

        # Row 3 (colC = -1e12) output must be finite.
        row3_colC = float(X_mutated.loc[3, colC])
        check(
            "row 3 colC output is finite",
            np.isfinite(row3_colC),
            f"(got {row3_colC})",
        )

        state_same = True
        if not state_before["proto_freq_map"].equals(pre.proto_freq_map):
            state_same = False
        if not state_before["service_freq_map"].equals(pre.service_freq_map):
            state_same = False
        for col, enc_before in state_before["encoders"].items():
            if not np.array_equal(
                enc_before.categories_, pre.encoders[col].categories_
            ):
                state_same = False
        if (
            state_before["scaler_data_min"] is not None
            and pre.scaler is not None
            and not np.array_equal(
                state_before["scaler_data_min"], pre.scaler.data_min_
            )
        ):
            state_same = False
        if (
            state_before["scaler_data_max"] is not None
            and pre.scaler is not None
            and not np.array_equal(
                state_before["scaler_data_max"], pre.scaler.data_max_
            )
        ):
            state_same = False
        if (
            state_before["numeric_imputer_statistics"] is not None
            and pre.numeric_imputer is not None
            and not np.array_equal(
                state_before["numeric_imputer_statistics"],
                pre.numeric_imputer.statistics_,
            )
        ):
            state_same = False
        if (
            state_before["categorical_imputer_statistics"] is not None
            and pre.categorical_imputer is not None
            and not np.array_equal(
                state_before["categorical_imputer_statistics"],
                pre.categorical_imputer.statistics_,
            )
        ):
            state_same = False
        if state_before["feature_columns"] != list(pre.feature_columns_):
            state_same = False
        if state_before["output_columns"] != list(pre.output_columns_):
            state_same = False
        if state_before["cols_to_scale"] != list(pre.cols_to_scale_):
            state_same = False
        check("fitted state unchanged after mutated transform", state_same)

        # ---- Strict unseen-protocol verification ----
        if "proto_freq" in X_mutated.columns and pre.scaler is not None:
            # unseen proto -> raw proto_freq = 0 (fillna default); after scaling
            # this must equal the scaler output for raw frequency 0.
            unseen_row_proto_freq = float(X_mutated.loc[6, "proto_freq"])
            proto_idx = list(pre.cols_to_scale_).index("proto_freq")
            # MinMaxScaler: X_scaled = (X - data_min) / (data_max - data_min)
            raw_zero_scaled = (
                0.0 - pre.scaler.data_min_[proto_idx]
            ) / (pre.scaler.data_max_[proto_idx] - pre.scaler.data_min_[proto_idx])
            check(
                "unseen proto proto_freq == scaler(raw_freq=0)",
                abs(unseen_row_proto_freq - raw_zero_scaled) < 1e-12,
                f"(got {unseen_row_proto_freq:.12f}, expected {raw_zero_scaled:.12f})",
            )
            # unseen proto -> is_rare_proto == 1 (raw 0 < 10)
            check(
                "unseen proto -> is_rare_proto == 1",
                int(X_mutated.loc[6, "is_rare_proto"]) == 1,
            )

        # ---- Unseen categoricals encoded as -1 by OrdinalEncoder ----
        for col_name, row_idx in [
            ("proto", 6),
            ("service", 7),
            ("state", 8),
        ]:
            if col_name in mutated.columns and col_name in pre.encoders:
                enc_val = float(X_mutated.loc[row_idx, col_name])
                check(
                    f"unseen {col_name} encoded as -1",
                    enc_val == -1.0,
                    f"(got {enc_val})",
                )

        # ---- Refitting with the SAME object must be idempotent ----
        r = Preprocessor()
        r.fit(tr)
        check(
            "refit: dur_log in feature_names_out",
            "dur_log" in r.get_feature_names_out(),
        )
        check(
            "refit: is_long_conn in feature_names_out",
            "is_long_conn" in r.get_feature_names_out(),
        )

        tr_nodur = tr.drop(columns=["dur"])
        r.fit(tr_nodur)
        X_nodur = r.transform(te.drop(columns=["dur"]))
        check("refit nodur: dur not in output columns", "dur" not in X_nodur.columns)
        check(
            "refit nodur: dur_log not in output columns",
            "dur_log" not in X_nodur.columns,
        )
        check(
            "refit nodur: is_long_conn not in output columns",
            "is_long_conn" not in X_nodur.columns,
        )
        check(
            "refit nodur: engineered_enabled[dur_log] is False",
            r.engineered_enabled["dur_log"] is False,
        )
        check(
            "refit nodur: engineered_enabled[is_long_conn] is False",
            r.engineered_enabled["is_long_conn"] is False,
        )
        check("refit nodur: dur not in cols_to_scale_", "dur" not in r.cols_to_scale_)
        check(
            "refit nodur: encoders keys == categorical_cols_",
            set(r.encoders) == set(r.categorical_cols_),
        )
        fresh = Preprocessor().fit(tr_nodur)
        X_fresh = fresh.transform(te.drop(columns=["dur"]))
        try:
            assert_frame_equal(X_nodur, X_fresh)
            check("refit nodur: equals fresh Preprocessor output", True)
        except AssertionError as exc:
            check("refit nodur: equals fresh Preprocessor output", False, str(exc)[:300])

        r.fit(tr)  # refit with the SAME object on original data
        try:
            assert_frame_equal(r.transform(te), X_test)
            check("refit same object: equals original pre.transform(te)", True)
        except AssertionError as exc:
            check("refit same object: equals original pre.transform(te)", False, str(exc)[:300])

        # ---- Leakage checks ----
        dur_idx = pre.cols_to_scale_.index("dur")
        check(
            "scaler data_max_ for dur == tr dur max",
            np.isclose(
                pre.scaler.data_max_[dur_idx], float(tr["dur"].max())
            ),
        )
        check(
            "scaler data_min_ for dur == tr dur min",
            np.isclose(
                pre.scaler.data_min_[dur_idx], float(tr["dur"].min())
            ),
        )

        # Test-only categories must NOT be in the training frequency map.
        test_only_proto = sorted(set(te["proto"]) - set(tr["proto"]))
        print(f"  test-only proto values: {test_only_proto}")
        test_only_service = sorted(set(te["service"]) - set(tr["service"]))
        print(f"  test-only service values: {test_only_service}")
        test_only_state = sorted(set(te["state"]) - set(tr["state"]))
        print(f"  test-only state values: {test_only_state}")
        proto_absent = all(p not in pre.proto_freq_map.index for p in test_only_proto)
        check("test-only proto absent from proto_freq_map.index", proto_absent)

        # ---- 6. Transform without label/attack_cat/id equals transform with them ----
        cols_no_target = [
            c
            for c in te.columns
            if c not in ("label", "attack_cat") and c.strip().lower() != "id"
        ]
        X_test_no_target = pre.transform(te[cols_no_target])
        check(
            "transform without target/id equals transform with them",
            X_test.equals(X_test_no_target),
        )

        # ---- 7. Clear ValueErrors ----
        feature_cols = [
            c
            for c in te.columns
            if c not in ("label", "attack_cat") and c.strip().lower() != "id"
        ]
        drop_col = feature_cols[0] if feature_cols else None
        ok = False
        if drop_col is not None:
            try:
                pre.transform(te.drop(columns=[drop_col]))
            except ValueError as exc:
                ok = drop_col in str(exc)
        check("missing feature column ValueError names it", ok, f"(dropped {drop_col})")

        ok = False
        try:
            Preprocessor().fit(tr.drop(columns=["label"]))
        except ValueError as exc:
            ok = "label" in str(exc)
        check("fit() without label raises ValueError", ok)

        ok = False
        try:
            bad = tr.copy()
            bad["label"] = 2
            Preprocessor().fit(bad)
        except ValueError:
            ok = True
        check("fit() with labels not in {0,1} raises ValueError", ok)

        # ---- 8. Fitting twice on the same data yields identical output ----
        pre_a = Preprocessor().fit(tr)
        pre_b = Preprocessor().fit(tr)
        check(
            "fit twice yields identical transform output",
            pre_a.transform(te).equals(pre_b.transform(te)),
        )

    except Exception as exc:  # 3f: catch anything outside check()
        print(f"[FAIL] UNCAUGHT EXCEPTION: {exc}")
        return 1

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    fails = [r for r in results if not r[1]]
    print(f"\n{'=' * 60}")
    print(f"SMOKE CHECK: {len(results) - len(fails)}/{len(results)} passed")
    for name, _, detail in fails:
        print(f"  FAIL: {name} {detail}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())