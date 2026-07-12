import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

# === Load Dataset ===
data_path = "archive/UNSW_NB15_engineered_minimal.csv"
df = pd.read_csv(data_path)

# === Encode Categorical Columns ===
label_encoder = LabelEncoder()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    if col != 'label':
        df[col] = label_encoder.fit_transform(df[col])

# === Prepare Features & Labels ===
X = df.drop(columns=['label', 'id', '    id', 'attack_cat'], errors='ignore')
y = df['label']

# === Split the Dataset ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# === Train the Model ===
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# === Predict & Evaluate ===
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

# === Save Metrics to File ===
with open("final_model_metrics.txt", "w") as f:
    f.write("UNSW-NB15 Detection Model Report\n")
    f.write(f"Accuracy: {accuracy:.4f}\n\n")
    f.write(report)

print("✅ Metrics report saved to 'final_model_metrics.txt'")
