import os
import glob
import pandas as pd
import numpy as np
import yaml
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load config
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

DATA_DIR = config['data']['offline_path']
PROCESSED_DATA_DIR = "data/processed/"
MODEL_DIR = "models/"

def load_data():
    csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")
    
    print(f"Loading files: {csv_files}")
    dfs = []
    for f in csv_files:
        print(f"Reading {f}...")
        df_chunk = pd.read_csv(f, low_memory=False)
        dfs.append(df_chunk)
        
    df = pd.concat(dfs, ignore_index=True)
    return df

def clean_data(df):
    print("Cleaning column names...")
    df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
    
    # Remove repeated headers in CIC-IDS2018 dataset
    if 'label' in df.columns:
        df = df[~df['label'].astype(str).str.lower().isin(['label'])]
        
    print("Converting features to numeric...")
    cols_to_convert = [c for c in df.columns if c != 'label']
    for c in cols_to_convert:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    
    # Dropping non-numeric identifiers for pure ML, but keeping for correlation if needed
    cols_to_drop = ['flow_id', 'src_ip', 'src_port', 'dst_ip', 'timestamp']
    drop_candidates = [c for c in cols_to_drop if c in df.columns]
    
    if drop_candidates:
        print(f"Dropping identifier columns: {drop_candidates}")
        df = df.drop(columns=drop_candidates)
    
    # Handle INF and NaN
    print("Handling Inf and NaN values...")
    df = df.replace([np.inf, -np.inf], np.nan)
    # Fill numeric columns NaN with 0
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    # Drop duplicates
    initial_shape = df.shape
    df = df.drop_duplicates()
    print(f"Dropped {initial_shape[0] - df.shape[0]} duplicate rows.")
    return df

def preprocess_and_select_features():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    df = load_data()
    df = clean_data(df)
    
    print("Encoding labels...")
    le = LabelEncoder()
    # Assuming 'label' is the target column in CIC-IDS2018
    # Sometimes it's 'Label', but we lowercased it to 'label'
    y = df['label']
    
    # Binary or Multiclass: We will do Multiclass based on the labels present
    y_encoded = le.fit_transform(y)
    joblib.dump(le, os.path.join(MODEL_DIR, 'label_encoder.joblib'))
    
    print(f"Classes found: {le.classes_}")
    
    X = df.drop(columns=['label'])
    
    # Ensure all remaining columns are numeric
    non_numeric = X.select_dtypes(exclude=[np.number]).columns
    if len(non_numeric) > 0:
        print(f"Dropping non-numeric columns before training: {non_numeric}")
        X = X.drop(columns=non_numeric)
    
    print("Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))
    
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    print("Feature Selection using RandomForest (Tree Importance)...")
    # Quick RF on a subset for feature selection (due to size)
    # Using 100,000 samples to find importance to save time
    sample_size = min(100000, len(X_scaled))
    X_sample, _, y_sample, _ = train_test_split(X_scaled, y_encoded, train_size=sample_size, stratify=y_encoded, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1, class_weight='balanced')
    rf.fit(X_sample, y_sample)
    
    importances = rf.feature_importances_
    # Select top 35 features
    top_k = 35
    indices = np.argsort(importances)[::-1][:top_k]
    selected_features = X.columns[indices].tolist()
    
    print(f"Selected Top {top_k} Features: {selected_features}")
    joblib.dump(selected_features, os.path.join(MODEL_DIR, 'selected_features.joblib'))
    
    # Subset X and save
    X_final = X_scaled[selected_features]
    
    # Save the processed data
    print("Saving processed data...")
    X_final['label'] = y_encoded
    
    # Using Parquet for efficiency
    out_path = os.path.join(PROCESSED_DATA_DIR, 'processed_train.parquet')
    X_final.to_parquet(out_path, index=False)
    print(f"Preprocessing completed. Saved to {out_path}.")

if __name__ == "__main__":
    preprocess_and_select_features()
