import os
import yaml
import joblib
import pandas as pd
import numpy as np
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_curve

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

PROCESSED_DATA = "data/processed/processed_train.parquet"
MODEL_DIR = "models/"

def metrics_at_low_fpr(y_true, y_probs, target_fpr=0.01):
    """Calculate precision and threshold at a given low False Positive Rate (FPR)."""
    # Assuming binary for the metric (0=Benign, >0=Attack). 
    # For multi-class, we use binary indicators (Benign vs Rest)
    y_true_bin = (y_true > 0).astype(int)
    y_probs_bin = y_probs.max(axis=1) if len(y_probs.shape) > 1 else y_probs
    
    # Fast workaround for probabilities shape
    if len(y_probs.shape) > 1:
        # P(Attack) = 1 - P(Benign)
        # Class 0 is usually Benign if label encoder sorted alphabetically (Benign starts with B)
        # Let's assume class 0 is Benign.
        y_probs_bin = 1.0 - y_probs[:, 0]
    
    precisions, recalls, thresholds = precision_recall_curve(y_true_bin, y_probs_bin)
    
    # We want max precision where FPR <= target_fpr
    # FPR = FP / (FP + TN)
    # A simplified approach for precision@recall or threshold tuning:
    
    from sklearn.metrics import roc_curve
    fpr, tpr, roc_thresh = roc_curve(y_true_bin, y_probs_bin)
    idx = np.where(fpr <= target_fpr)[0][-1]
    best_thresh = roc_thresh[idx]
    
    # Find corresponding precision
    y_pred_tuned = (y_probs_bin >= best_thresh).astype(int)
    from sklearn.metrics import precision_score, recall_score
    p = precision_score(y_true_bin, y_pred_tuned, zero_division=0)
    r = recall_score(y_true_bin, y_pred_tuned, zero_division=0)
    
    return p, r, best_thresh

def train_primary():
    print(f"Loading data from {PROCESSED_DATA}...")
    df = pd.read_parquet(PROCESSED_DATA)
    
    X = df.drop(columns=['label'])
    y = df['label']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    print("Applying SMOTE to minority classes on training set only...")
    # Low k_neighbors handles extreme minority classes
    smote = SMOTE(sampling_strategy='not majority', random_state=42, k_neighbors=1)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    print("Training LightGBM Primary Model with SMOTE and balanced weights...")
    params = config['model'].get('lightgbm_params', {'class_weight': 'balanced'})
    clf = LGBMClassifier(**params, random_state=42, n_jobs=-1)
    
    clf.fit(X_train_res, y_train_res)
    
    print("Evaluating Primary Model...")
    y_probs = clf.predict_proba(X_test)
    prob_malicious = config['thresholds'].get('prob_malicious', 0.5)
    
    # Custom predict based on threshold
    # assuming class 0 is Benign
    y_pred_default = np.argmax(y_probs, axis=1)
    
    y_pred = []
    malicious_probs = 1.0 - y_probs[:, 0]
    for i in range(len(y_probs)):
        if malicious_probs[i] >= prob_malicious:
            # Max prob among attacks (idx 1 onwards)
            attack_class = np.argmax(y_probs[i, 1:]) + 1
            y_pred.append(attack_class)
        else:
            y_pred.append(0) # Benign
    y_pred = np.array(y_pred)
    
    print(f"\nClassification Report (Custom Threshold {prob_malicious}):")
    print(classification_report(y_test, y_pred, digits=4))
    
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print(f"Weighted F1 Score: {weighted_f1:.4f}")
    
    fpr_target = config['thresholds'].get('fpr_target', 0.01)
    try:
        p_low_fpr, r_low_fpr, thresh = metrics_at_low_fpr(y_test, y_probs, target_fpr=fpr_target)
        print(f"At FPR <= {fpr_target} -> Precision: {p_low_fpr:.4f}, Recall: {r_low_fpr:.4f}, Threshold: {thresh:.4f}")
    except Exception as e:
        print(f"Could not calculate low FPR metric: {e}")
        
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save Model
    joblib.dump(clf, os.path.join(MODEL_DIR, "lgbm_model.joblib"))
    print("Saved Primary Model.")
    
    # SHAP Explainer
    print("Pre-computing SHAP Explainer...")
    background_size = min(1000, len(X_train))
    background = shap.sample(X_train, background_size)
    explainer = shap.TreeExplainer(clf)
    joblib.dump(explainer, os.path.join(MODEL_DIR, "shap_explainer.joblib"))
    joblib.dump(background, os.path.join(MODEL_DIR, "shap_background.joblib"))
    print("Saved SHAP Explainer and background data.")

    return X_train, y_train

def train_fallback(X_train, y_train):
    print("\nTraining Isolation Forest Fallback Model...")
    X_benign = X_train[y_train == 0]
    
    if len(X_benign) == 0:
        print("Warning: No class 0 found. Training Isolation Forest on all data.")
        X_benign = X_train
        
    contamination = config['model'].get('anomaly_contamination', 0.01)
    iso_forest = IsolationForest(n_estimators=100, contamination=contamination, random_state=42, n_jobs=-1)
    iso_forest.fit(X_benign)
    
    joblib.dump(iso_forest, os.path.join(MODEL_DIR, "isolation_forest.joblib"))
    print("Saved Fallback Model.")

if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    X_train, y_train = train_primary()
    train_fallback(X_train, y_train)
    print("Training pipeline finished.")
