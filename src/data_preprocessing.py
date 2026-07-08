# src/data_preprocessing.py
# Handles loading, encoding, scaling, and splitting loan data

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

def load_and_preprocess(filepath):
    """
    Load loan dataset, engineer features, encode categoricals,
    scale numerics, handle class imbalance using SMOTE,
    and return train/test splits.
    """
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows and {df.shape[1]} columns.")
    print(f"\nApproval Rate: {df['approved'].mean()*100:.1f}%")

    # ── Feature Engineering ────────────────────────────────
    # Income to loan ratio — key risk indicator
    df['income_to_loan_ratio'] = df['income'] / df['loan_amount']

    # Monthly EMI estimate
    df['monthly_emi'] = df['loan_amount'] / df['loan_term']

    # EMI burden — what % of monthly income goes to EMI
    df['emi_burden'] = df['monthly_emi'] / (df['income'] / 12)

    # Debt to income ratio
    df['debt_to_income'] = (df['existing_loans'] * 5000) / df['income']

    # Credit score category
    df['credit_category'] = pd.cut(
        df['credit_score'],
        bins=[0, 580, 670, 740, 800, 850],
        labels=[0, 1, 2, 3, 4]
    ).astype(int)

    # ── Encode Categoricals ────────────────────────────────
    edu_map = {'High School': 0, 'Bachelor': 1, 'Master': 2, 'PhD': 3}
    area_map = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}

    df['education']     = df['education'].map(edu_map)
    df['property_area'] = df['property_area'].map(area_map)

    # ── Features and Target ────────────────────────────────
    X = df.drop(columns=['approved'])
    y = df['approved']

    # ── Train/Test Split ───────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
        # stratify ensures same approval ratio in train and test
    )

    # ── Handle Class Imbalance with SMOTE ──────────────────
    # SMOTE creates synthetic samples of minority class (approved)
    # Only applied to training data — never to test data!
    print(f"\nBefore SMOTE — Train distribution:")
    print(y_train.value_counts())

    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    print(f"\nAfter SMOTE — Train distribution:")
    print(pd.Series(y_train).value_counts())

    # ── Scale Numerical Features ───────────────────────────
    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X.columns
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test),
        columns=X.columns
    )

    print(f"\nFinal Train size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test