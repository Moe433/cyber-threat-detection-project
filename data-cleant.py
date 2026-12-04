import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("data-cleant")

TRAIN_PATH = "archive/UNSW_NB15_training-set.csv"
TEST_PATH = "archive/UNSW_NB15_testing-set.csv"
TRAIN_CLEANED = "archive/UNSW_NB15_train_cleaned.csv"
TEST_CLEANED = "archive/UNSW_NB15_test_cleaned.csv"
TRAIN_CAPPED = "archive/UNSW_NB15_train_capped.csv"
MULTIPLICITY_CAP = 5


def _strip_columns(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    return df


def _id_columns(df):
    return [c for c in df.columns if c.strip().lower() == "id"]


def _conflict_clean_and_cap(df):
    """Remove conflicting feature groups and cap observations by feature group."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["label"]).copy()
    id_cols = _id_columns(df)
    feat_cols = [
        c for c in df.columns
        if c not in id_cols
        and c.strip().lower() not in ("label", "attack_cat")
    ]
    label_counts = df.groupby(feat_cols, dropna=False)["label"].nunique()
    conflicting = label_counts[label_counts > 1]
    if not conflicting.empty:
        conflict_keys = set(
            tuple(values)
            for values in conflicting.reset_index()[feat_cols].itertuples(
                index=False,
                name=None,
            )
        )
        row_keys = df[feat_cols].fillna("__MISS__").apply(tuple, axis=1)
        df = df.loc[row_keys.map(lambda key: key not in conflict_keys)].copy()

    capped_groups = []
    for _, group in df.groupby(feat_cols, dropna=False, sort=False):
        capped_groups.append(group.iloc[:MULTIPLICITY_CAP].copy())
    return pd.concat(capped_groups, ignore_index=True)


def main():
    # --- Load train and test separately (never concatenate) ----------------
    train = _strip_columns(pd.read_csv(TRAIN_PATH))
    log.info("Loaded train: %s rows x %s cols", *train.shape)
    test = _strip_columns(pd.read_csv(TEST_PATH))
    log.info("Loaded test: %s rows x %s cols", *test.shape)

    # --- TRAIN: drop rows with a missing label ----------------------------
    before = len(train)
    train = train.dropna(subset=["label"])
    log.info("Train: dropped %d rows with missing label -> %d rows",
             before - len(train), len(train))

    # --- TRAIN: drop exact duplicates on features + label (ignore id,
    # attack_cat). attack_cat is unreliable after this step; the policy
    # targets the binary label; a multiclass model would need cleaning
    # keyed on attack_cat. ----------------------------------------------
    id_cols = _id_columns(train)
    dedup_cols = [c for c in train.columns
                  if c not in id_cols and c.strip().lower() != "attack_cat"]
    before = len(train)
    train = train.drop_duplicates(subset=dedup_cols, keep="first")
    log.info("Train: dropped %d exact duplicates (features + label, "
             "ignoring id and attack_cat) -> %d rows",
             before - len(train), len(train))

    # --- TRAIN: drop every row in any feature group with conflicting labels
    # (features = all columns except id, label, attack_cat) -----------------
    feat_cols = [c for c in train.columns
                 if c not in id_cols
                 and c.strip().lower() not in ("label", "attack_cat")]
    group_info = train.groupby(feat_cols, sort=False).agg(
        n_labels=("label", "nunique"),
        n_rows=("label", "size"),
    ).reset_index()
    conflict_group_info = group_info[group_info["n_labels"] > 1]
    n_conflicting_groups = len(conflict_group_info)
    conflict_keys = conflict_group_info[feat_cols].copy()
    conflict_keys["_conflict"] = True
    train = train.merge(conflict_keys, on=feat_cols, how="left")
    n_rows_in_conflict = int(train["_conflict"].notna().sum())
    train = train[train["_conflict"].isna()].drop(columns=["_conflict"])
    log.info("Train: dropped %d rows in %d conflicting label groups -> %d rows",
             n_rows_in_conflict, n_conflicting_groups, len(train))

    # --- Save derived train (attack_cat and id carried through) -----------
    train.to_csv(TRAIN_CLEANED, index=False)
    log.info("Saved %s (%d rows)", TRAIN_CLEANED, len(train))

    # --- CAPPED MULTIPLICITY RELEASE DATA (training-only experiment) -------
    # Rebuild from the official training file: remove missing labels and
    # conflicting feature groups, retain at most five observations per
    # remaining feature group, and preserve the group's original label.
    multiplicity_source = _strip_columns(pd.read_csv(TRAIN_PATH))
    train_capped = _conflict_clean_and_cap(multiplicity_source)
    train_capped.to_csv(TRAIN_CAPPED, index=False)
    log.info(
        "Saved %s (%d rows, max multiplicity %d)",
        TRAIN_CAPPED,
        len(train_capped),
        MULTIPLICITY_CAP,
    )

    # --- OFFICIAL TEST: drop ONLY rows with a missing label ---------------
    # No deduplication, no other filtering.
    before = len(test)
    test = test.dropna(subset=["label"])
    log.info("Test: dropped %d rows with missing label -> %d rows "
             "(no deduplication, no other filtering)",
             before - len(test), len(test))

    test.to_csv(TEST_CLEANED, index=False)
    log.info("Saved %s (%d rows)", TEST_CLEANED, len(test))


if __name__ == "__main__":
    main()
