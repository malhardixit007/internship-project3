# src/model.py
# Trains multiple classifiers and selects the best one

import joblib
import os
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=10,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
        eval_metric='logloss'
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )
}

def train_all_models(X_train, y_train, X_test, y_test,
                     log_path='logs/training_log.txt'):
    """Train all classifiers, log results, return best model"""
    os.makedirs('logs', exist_ok=True)
    results = {}

    with open(log_path, 'w') as log:
        log.write("=== LOAN APPROVAL TRAINING LOG ===\n\n")

        for name, model in MODELS.items():
            print(f"\nTraining: {name}...")
            start = time.time()

            model.fit(X_train, y_train)
            y_pred     = model.predict(X_test)
            y_prob     = model.predict_proba(X_test)[:, 1]

            accuracy   = accuracy_score(y_test, y_pred)
            f1         = f1_score(y_test, y_pred)
            auc        = roc_auc_score(y_test, y_prob)
            elapsed    = time.time() - start

            results[name] = {
                'model'   : model,
                'y_pred'  : y_pred,
                'y_prob'  : y_prob,
                'accuracy': round(accuracy * 100, 2),
                'f1'      : round(f1, 4),
                'auc'     : round(auc, 4)
            }

            line = (f"{name}: Accuracy={accuracy*100:.2f}%, "
                    f"F1={f1:.4f}, AUC={auc:.4f}, Time={elapsed:.1f}s")
            print(line)
            log.write(line + "\n")

    # Pick best model by highest AUC score
    # AUC is best metric for imbalanced binary classification
    best_name = max(results, key=lambda k: results[k]['auc'])
    print(f"\n✅ Best Model: {best_name} "
          f"(AUC={results[best_name]['auc']})")

    return best_name, results

def save_best_model(model, path='models/best_model.pkl'):
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved → {path}")