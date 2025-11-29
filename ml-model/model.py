import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from ydata_profiling import ProfileReport

script_dir = Path(__file__).parent
file_path = script_dir / 'Expresso_churn_dataset.csv'

# Import Data
df = pd.read_csv(file_path)

# Basic Exploration
print("Dataset Shape:", df.shape)
print(df.info())

# Pandas Profiling Report
profile = ProfileReport(df, title="Expresso Churn Profiling Report")
profile.to_file("churn_report.html")

# Handle Missing Values
numeric_features = df.select_dtypes(include=[np.number]).columns
categorical_features = df.select_dtypes(exclude=[np.number]).columns

# Fill numeric NaNs with 0
df[numeric_features] = df[numeric_features].fillna(0)

# Fill categorical NaNs with 'Unknown' or Mode
for col in categorical_features:
    df[col] = df[col].fillna(df[col].mode()[0])

# Remove Duplicates
print(f"Duplicates before: {df.duplicated().sum()}")
df.drop_duplicates(inplace=True)
print(f"Duplicates after: {df.duplicated().sum()}")

# Handle Outliers (Simple Quantile Clipping for Data Volume/Revenue)
# Clipping extreme values to the 99th percentile to avoid skewing the model
cols_to_clip = ['REVENUE', 'MONTANT', 'DATA_VOLUME']
for col in cols_to_clip:
    upper_limit = df[col].quantile(0.99)
    df[col] = np.where(df[col] > upper_limit, upper_limit, df[col])

# Feature Engineering & Encoding
# We drop user_id as it is not predictive
df = df.drop('user_id', axis=1)

# Re-identify categorical columns after dropping ID
categorical_features = df.select_dtypes(exclude=[np.number]).columns

# Dictionary to store encoders for the Streamlit app
encoders = {}

for col in categorical_features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Train/Test Split
X = df.drop('CHURN', axis=1)
y = df['CHURN']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Evaluation
y_pred = rf_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save Model, Encoders, and Feature List
with open('churn_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

with open('encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)

with open('features.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)
