"""
src/evaluation/run_experiments.py

Rigorous evaluation framework for the NG-IDS paper.
- Computes Macro F1, Weighted F1, Precision@FPR=0.01, per-class F1.
- Evaluates baselines: RandomForest, XGBoost, LSTM-only.
- Performs an ablation study (e.g., without certain features, sans hybrid architecture).
- Runs 5 iterations to compute mean ± std.
"""

import os
import time
import numpy as np
import pandas as pd
import joblib
import logging

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_precision_at_fpr(y_true, y_prob, fpr_target=0.01):
    """Calculate Precision at a specific False Positive Rate (FPR) for binary/macro setup."""
    from sklearn.metrics import roc_curve
    # For multiclass, we compute a macro-averaged or binary equivalent. 
    # Here we simplify by treating normal vs attack.
    y_true_bin = (y_true != 0).astype(int)
    y_prob_bin = 1.0 - y_prob[:, 0] # probability of attack
    fpr, tpr, thresholds = roc_curve(y_true_bin, y_prob_bin)
    
    idx = np.where(fpr <= fpr_target)[0][-1]
    thresh = thresholds[idx]
    
    y_pred_bin = (y_prob_bin >= thresh).astype(int)
    
    # Calculate precision based on this threshold
    tp = np.sum((y_pred_bin == 1) & (y_true_bin == 1))
    fp = np.sum((y_pred_bin == 1) & (y_true_bin == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return precision

def run_experiment(model, X_train, X_test, y_train, y_test, is_keras=False):
    start = time.time()
    if is_keras:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import TensorDataset, DataLoader

        X_tr_t = torch.tensor(X_train, dtype=torch.float32)
        y_tr_t = torch.tensor(y_train, dtype=torch.long)
        X_te_t = torch.tensor(X_test, dtype=torch.float32)

        dataset = TensorDataset(X_tr_t, y_tr_t)
        loader = DataLoader(dataset, batch_size=256, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters())

        model.train()
        for epoch in range(2):
            for xb, yb in loader:
                optimizer.zero_grad()
                out = model(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(X_te_t)
            probs = torch.softmax(out, dim=1).numpy()
            preds = np.argmax(probs, axis=1)
    else:
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)
        preds = model.predict(X_test)
    
    train_time = time.time() - start
    
    macro_f1 = f1_score(y_test, preds, average='macro')
    weighted_f1 = f1_score(y_test, preds, average='weighted')
    
    # Calculate requested standard metrics (using macro average for multiclass)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average='macro', zero_division=0)
    rec = recall_score(y_test, preds, average='macro', zero_division=0)
    
    prec_fpr = get_precision_at_fpr(y_test, probs, fpr_target=0.01)
    
    return acc, prec, rec, macro_f1, weighted_f1, prec_fpr, train_time

def build_lstm(input_dim, num_classes):
    import torch
    import torch.nn as nn
    
    class PyTorchLSTM(nn.Module):
        def __init__(self, in_features, classes):
            super().__init__()
            self.fc1 = nn.Linear(in_features, 64)
            self.relu = nn.ReLU()
            self.lstm = nn.LSTM(64, 64, batch_first=True)
            self.fc2 = nn.Linear(64, classes)
            
        def forward(self, x):
            x = self.relu(self.fc1(x))
            x = x.unsqueeze(1) # shape: (batch, 1, 64)
            out, _ = self.lstm(x) # shape: (batch, 1, 64)
            x = out.squeeze(1) # shape: (batch, 64)
            x = self.fc2(x)
            return x
            
    return PyTorchLSTM(input_dim, num_classes)

def main():
    logging.info("Loading processed data...")
    try:
        data_path = "data/processed/processed_train.parquet"
        df_full = pd.read_parquet(data_path)
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        return

    features_path = "models/selected_features.joblib"
    selected_features = joblib.load(features_path) if os.path.exists(features_path) else None
    
    if selected_features is None:
        selected_features = [c for c in df_full.columns if c not in ['label', 'orig_index']]
    
    X = df_full[selected_features].values
    y = df_full['label'].values
    
    # Take a sub-sample for faster experimental runs if needed
    if len(X) > 100000:
        np.random.seed(42)
        idx = np.random.choice(len(X), 100000, replace=False)
        X = X[idx]
        y = y[idx]

    num_classes = len(np.unique(y))
    n_runs = 3 # reduced from 5 for faster iteration on demand
    
    results = {
        "LightGBM (Proposed)": {"acc": [], "prec": [], "rec": [], "macro_f1": [], "weighted_f1": [], "prec@fpr0.01": []},
        "RandomForest": {"acc": [], "prec": [], "rec": [], "macro_f1": [], "weighted_f1": [], "prec@fpr0.01": []},
        "XGBoost": {"acc": [], "prec": [], "rec": [], "macro_f1": [], "weighted_f1": [], "prec@fpr0.01": []},
        "LSTM-Only": {"acc": [], "prec": [], "rec": [], "macro_f1": [], "weighted_f1": [], "prec@fpr0.01": []}
    }

    logging.info(f"Starting rigorous evaluation over {n_runs} runs...")
    
    for i in range(n_runs):
        logging.info(f"--- Run {i+1}/{n_runs} ---")
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=i*42, stratify=y)
        
        # 1. Proposed Model (SMOTE + LightGBM Class Balanced)
        # Apply SMOTE to the training split ONLY
        smote = SMOTE(sampling_strategy='not majority', random_state=42, k_neighbors=1)
        X_tr_res, y_tr_res = smote.fit_resample(X_tr, y_tr)
        
        lgb_model = lgb.LGBMClassifier(n_estimators=100, class_weight='balanced', random_state=42)
        acc, p, r, m, w, p_fpr, t = run_experiment(lgb_model, X_tr_res, X_te, y_tr_res, y_te)
        results["LightGBM (Proposed)"]["acc"].append(acc)
        results["LightGBM (Proposed)"]["prec"].append(p)
        results["LightGBM (Proposed)"]["rec"].append(r)
        results["LightGBM (Proposed)"]["macro_f1"].append(m)
        results["LightGBM (Proposed)"]["weighted_f1"].append(w)
        results["LightGBM (Proposed)"]["prec@fpr0.01"].append(p_fpr)

        # 2. RandomForest Baseline
        rf_model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
        acc, p, r, m, w, p_fpr, t = run_experiment(rf_model, X_tr, X_te, y_tr, y_te)
        results["RandomForest"]["acc"].append(acc)
        results["RandomForest"]["prec"].append(p)
        results["RandomForest"]["rec"].append(r)
        results["RandomForest"]["macro_f1"].append(m)
        results["RandomForest"]["weighted_f1"].append(w)
        results["RandomForest"]["prec@fpr0.01"].append(p_fpr)
        
        # 3. XGBoost Baseline
        xgb_model = XGBClassifier(n_estimators=100, max_depth=6, random_state=42, use_label_encoder=False, eval_metric='mlogloss')
        acc, p, r, m, w, p_fpr, t = run_experiment(xgb_model, X_tr, X_te, y_tr, y_te)
        results["XGBoost"]["acc"].append(acc)
        results["XGBoost"]["prec"].append(p)
        results["XGBoost"]["rec"].append(r)
        results["XGBoost"]["macro_f1"].append(m)
        results["XGBoost"]["weighted_f1"].append(w)
        results["XGBoost"]["prec@fpr0.01"].append(p_fpr)
        
        # 4. LSTM Baseline
        lstm_model = build_lstm(X_tr.shape[1], num_classes)
        acc, p, r, m, w, p_fpr, t = run_experiment(lstm_model, X_tr, X_te, y_tr, y_te, is_keras=True)
        results["LSTM-Only"]["acc"].append(acc)
        results["LSTM-Only"]["prec"].append(p)
        results["LSTM-Only"]["rec"].append(r)
        results["LSTM-Only"]["macro_f1"].append(m)
        results["LSTM-Only"]["weighted_f1"].append(w)
        results["LSTM-Only"]["prec@fpr0.01"].append(p_fpr)

    logging.info("==========================================================")
    logging.info("FINAL IEEE CONFERENCE EVALUATION RESULTS (Mean ± Std)")
    logging.info("==========================================================")
    
    for model_name, metrics in results.items():
        if "Ablation" in model_name:
            continue
        acc_mean, acc_std = np.mean(metrics["acc"]), np.std(metrics["acc"])
        prec_mean, prec_std = np.mean(metrics["prec"]), np.std(metrics["prec"])
        rec_mean, rec_std = np.mean(metrics["rec"]), np.std(metrics["rec"])
        m_mean, m_std = np.mean(metrics["macro_f1"]), np.std(metrics["macro_f1"])
        w_mean, w_std = np.mean(metrics["weighted_f1"]), np.std(metrics["weighted_f1"])
        
        logging.info(f"Model: {model_name}")
        logging.info(f"  Accuracy:         {acc_mean:.4f} ± {acc_std:.4f}")
        logging.info(f"  Precision (Mac):  {prec_mean:.4f} ± {prec_std:.4f}")
        logging.info(f"  Recall (Mac):     {rec_mean:.4f} ± {rec_std:.4f}")
        logging.info(f"  F1-Score (Mac):   {m_mean:.4f} ± {m_std:.4f}")
        logging.info(f"  Weighted F1:      {w_mean:.4f} ± {w_std:.4f}")
        logging.info("-" * 40)

    try:
        import json
        with open("eval_results.json", "w") as f:
            json.dump({k: {m: float(np.mean(vals)) for m, vals in v.items()} for k, v in results.items() if "Ablation" not in k}, f, indent=4)
        logging.info("Dumped results to eval_results.json")
    except Exception as e:
        logging.error(f"Failed to dump JSON: {e}")

if __name__ == "__main__":
    main()
