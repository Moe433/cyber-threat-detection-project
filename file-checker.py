import pandas as pd
import glob


def check_files(folder_path):
    """Checks CSV files for labels using common encodings"""
    encodings = ['utf-8', 'ISO-8859-1', 'latin1']  # Most common encodings

    for file in glob.glob(f"{folder_path}/*.csv"):
        print(f"\nChecking: {file}")

        for encoding in encodings:
            try:
                df = pd.read_csv(file, nrows=1, encoding=encoding)
                has_labels = any(col in df.columns for col in ['attack_cat', 'label'])
                status = "✅ HAS LABELS" if has_labels else "⚠️  NO LABELS"
                print(f"{status} | Encoding: {encoding}")
                break  # Stop if successful
            except Exception:
                continue
        else:
            print("🚨 FAILED to read with common encodings")


# Usage
check_files("archive")
