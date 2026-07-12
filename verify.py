import pandas as pd


def verify_labels(file_path):
    try:
        df = pd.read_csv(file_path, nrows=5)
        print(f"\n=== File: {file_path.split('/')[-1]} ===")

        # Check for label columns (case insensitive)
        label_cols = [col for col in df.columns if col.lower() in ['label', 'attack_cat']]

        if not label_cols:
            print("⚠️  No label columns found")
            return

        print("Label columns found:", label_cols)

        # Display sample labels
        if 'attack_cat' in df.columns:
            print("\nAttack categories sample:")
            print(df[['label', 'attack_cat']].head(3))
        else:
            print("\nBinary labels sample:")
            print(df['label'].head(3))

    except Exception as e:
        print(f"🚨 Error reading file: {str(e)}")


# Check both labeled files
verify_labels("archive/UNSW_NB15_training-set.csv")
verify_labels("archive/UNSW_NB15_testing-set.csv")
