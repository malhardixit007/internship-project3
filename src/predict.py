# src/predict.py
# Predict loan approval for a new applicant

import joblib
import pandas as pd
import numpy as np

def predict_loan(applicant: dict,
                 model_path='models/best_model.pkl'):
    """
    Pass applicant details as dictionary.
    Returns: 'APPROVED' or 'REJECTED' with confidence %
    """
    model = joblib.load(model_path)

    # ── Encode categoricals same as preprocessing ──────────
    edu_map  = {'High School': 0, 'Bachelor': 1, 'Master': 2, 'PhD': 3}
    area_map = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}

    d = applicant.copy()
    d['education']     = edu_map[d['education']]
    d['property_area'] = area_map[d['property_area']]

    # ── Engineer same features as training ─────────────────
    d['income_to_loan_ratio'] = d['income'] / d['loan_amount']
    d['monthly_emi']          = d['loan_amount'] / d['loan_term']
    d['emi_burden']           = d['monthly_emi'] / (d['income'] / 12)
    d['debt_to_income']       = (d['existing_loans'] * 5000) / d['income']

    if   d['credit_score'] >= 800: d['credit_category'] = 4
    elif d['credit_score'] >= 740: d['credit_category'] = 3
    elif d['credit_score'] >= 670: d['credit_category'] = 2
    elif d['credit_score'] >= 580: d['credit_category'] = 1
    else:                           d['credit_category'] = 0

    df         = pd.DataFrame([d])
    prediction = model.predict(df)[0]
    confidence = model.predict_proba(df)[0][prediction] * 100

    result = "✅ APPROVED" if prediction == 1 else "❌ REJECTED"
    print(f"\nLoan Application Result: {result}")
    print(f"Confidence: {confidence:.1f}%")
    print(f"Credit Score: {applicant['credit_score']} | "
          f"Income: ₹{applicant['income']:,} | "
          f"Loan Amount: ₹{applicant['loan_amount']:,}")
    return prediction

if __name__ == '__main__':
    applicant = {
        'age'              : 32,
        'income'           : 75000,
        'loan_amount'      : 150000,
        'loan_term'        : 60,
        'credit_score'     : 720,
        'employment_years' : 5,
        'num_dependents'   : 2,
        'existing_loans'   : 1,
        'education'        : 'Bachelor',
        'property_area'    : 'Urban',
        'self_employed'    : 0,
        'married'          : 1,
    }
    predict_loan(applicant)