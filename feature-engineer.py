import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler


def engineer_minimal_features(df):
    df = df.copy()

    # Protocol features
    if 'proto' in df.columns:
        df['proto_freq'] = df.groupby('proto')['proto'].transform('count')
        df['is_rare_proto'] = (df['proto_freq'] < 10).astype(int)

    # Service features
    if 'service' in df.columns:
        df['service_freq'] = df.groupby('service')['service'].transform('count')
        df['is_unknown_service'] = (df['service'] == 'unknown').astype(int)

    # Duration features
    if 'dur' in df.columns:
        df['dur_log'] = np.log1p(df['dur'])
        df['is_long_conn'] = (df['dur'] > 60).astype(int)

    # State features
    if 'state' in df.columns:
        df['is_rejected'] = (df['state'] == 'REJ').astype(int)
        df['is_reset'] = (df['state'].str.contains('RST', na=False)).astype(int)

    # Normalization
    num_cols = [col for col in ['dur', 'dur_log', 'proto_freq', 'service_freq']
                if col in df.columns]
    if num_cols:
        scaler = MinMaxScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])

    return df


if __name__ == "__main__":
    try:
        # Paths relative to the project root
        input_dir = "archive/"
        output_dir = "archive/"

        input_path = os.path.join(input_dir, "UNSW_NB15_combined_cleaned.csv")
        output_path = os.path.join(output_dir, "UNSW_NB15_engineered_minimal.csv")

        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found at: {input_path}")

        print(f"🔍 Loading data from: {input_path}")
        df = pd.read_csv(input_path)

        print("⚙️ Engineering features...")
        engineered_df = engineer_minimal_features(df)

        engineered_df.to_csv(output_path, index=False)
        print(f"✅ Saved to: {output_path}")
        print("\nNew features:", [col for col in engineered_df.columns if col not in df.columns])

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("\nDebug Tips:")
        print("- Verify the file exists at the specified path")
        print("- Check file permissions (try `ls -l {input_path}`)")
        print("- If using Jupyter, check your working directory with `!pwd`")
