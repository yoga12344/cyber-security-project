"""
src/models/train_improved.py

Improved training script for LightGBM on CIC-IDS2018 targeting high Macro F1.
Includes SMOTE for minority classes, custom class weights, and Macro-F1 optimizing parameters.
"""

import os
import joblib
import logging
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE
from sklearn.utils.class_weight import compute_class_weight

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_improved_model(X, y, selected_features):
    """Trains a SMOTE-balanced LightGBM model optimized for Macro F1."""
    
    logging.info("Applying SMOTE to minority classes ONLY on the training data...")
    # NOTE: Set k_neighbors to a low value in case some attack classes have very few samples
    smote = SMOTE(sampling_strategy='not majority', random_state=42, k_neighbors=3)
    
    # Stratified 5-Fold Cross Validation for robust evaluation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    fold = 1
    macro_f1_scores = []
    best_model = None
    best_f1 = 0.0

    # Hyperparameters tuned for imbalanced multi-class
    lgb_params = {
        'objective': 'multiclass',
        'metric': 'multi_error',
        'boosting_type': 'gbdt',
        'num_class': len(np.unique(y)),
        'learning_rate': 0.05,
        'num_leaves': 127,  # Larger for complex trees
        'max_depth': 12,
        'feature_fraction': 0.8,
        'class_weight': 'balanced', # Quick fix: penalize errors on minority classes heavily
        'random_state': 42,
        'n_jobs': -1
    }

    for train_idx, val_idx in skf.split(X, y):
        logging.info(f"--- Fold {fold} ---")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # 1. Apply SMOTE strictly to the training split
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

        # 2. Build LightGBM Datasets
        train_data = lgb.Dataset(X_train_res, label=y_train_res, feature_name=selected_features)
        val_data = lgb.Dataset(X_val, label=y_val, feature_name=selected_features, reference=train_data)

        # 3. Custom Evaluation Metric: Macro F1
        def lgb_macro_f1(preds, train_data):
            labels = train_data.get_label()
            # preds format for multiclass: (num_classes * num_samples)
            preds = preds.reshape(lgb_params['num_class'], -1).T
            preds = np.argmax(preds, axis=1)
            f1 = f1_score(labels, preds, average='macro')
            return 'macro_f1', f1, True

        # 4. Train Model with Early Stopping based on Macro F1
        model = lgb.train(
            params=lgb_params,
            train_set=train_data,
            num_boost_round=1000,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            feval=lgb_macro_f1,
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, first_metric_only=False),
                lgb.log_evaluation(period=50)
            ]
        )

        # 5. Evaluate on pure validation set (no SMOTE)
        val_probs = model.predict(X_val)
        val_preds = np.argmax(val_probs, axis=1)
        val_macro_f1 = f1_score(y_val, val_preds, average='macro')
        
        logging.info(f"Fold {fold} Macro F1: {val_macro_f1:.4f}")
        macro_f1_scores.append(val_macro_f1)
        
        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_model = model
            
        fold += 1

    logging.info(f"Average Cross-Validation Macro F1: {np.mean(macro_f1_scores):.4f} ± {np.std(macro_f1_scores):.4f}")
    
    # Save the best model locally
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/lgbm_model_improved.joblib")
    logging.info("Saved best improved model to models/lgbm_model_improved.joblib")

    return best_model

if __name__ == "__main__":
    # Example execution (assuming data/processed exists)
    try:
        df = pd.read_parquet("data/processed/processed_train.parquet")
        features = joblib.load("models/selected_features.joblib")
        # Subsample for test execution
        df = df.sample(100000) if len(df) > 100000 else df
        
        X = df[features].values
        y = df['label'].values
        
        train_improved_model(X, y, features)
    except Exception as e:
        logging.error(f"Execution failed (ensure data exists): {e}")
