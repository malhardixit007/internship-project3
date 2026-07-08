# generate_data.py
# Run this ONCE to generate your loan dataset

import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 2000

# ── Applicant Features ─────────────────────────────────────
age             = np.random.randint(21, 65, n)
income          = np.random.randint(20000, 150000, n)
loan_amount     = np.random.randint(5000, 500000, n)
loan_term       = np.random.choice([12, 24, 36, 48, 60, 120, 180, 240, 360], n)
credit_score    = np.random.randint(300, 850, n)
employment_years= np.random.randint(0, 30, n)
num_dependents  = np.random.randint(0, 5, n)
existing_loans  = np.random.randint(0, 5, n)
education       = np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n)
property_area   = np.random.choice(['Urban', 'Semiurban', 'Rural'], n)
self_employed   = np.random.choice([0, 1], n, p=[0.8, 0.2])
married         = np.random.choice([0, 1], n, p=[0.4, 0.6])

# ── Generate realistic approval labels ─────────────────────
approved = []
for i in range(n):
    score = 0

    # Credit score is the most important factor
    if credit_score[i] >= 750:   score += 5
    elif credit_score[i] >= 700: score += 4
    elif credit_score[i] >= 650: score += 2
    elif credit_score[i] >= 600: score += 1
    else:                        score -= 2

    # Income to loan ratio
    ratio = income[i] / loan_amount[i]
    if ratio >= 0.5:   score += 4
    elif ratio >= 0.3: score += 2
    elif ratio >= 0.1: score += 1
    else:              score -= 2

    # Employment stability
    if employment_years[i] >= 5:  score += 2
    elif employment_years[i] >= 2: score += 1
    else:                          score -= 1

    # Existing loans (risk factor)
    if existing_loans[i] == 0:   score += 2
    elif existing_loans[i] <= 2: score += 0
    else:                         score -= 2

    # Education
    if education[i] in ['Master', 'PhD']:    score += 1
    elif education[i] == 'Bachelor':          score += 0
    else:                                     score -= 1

    # Add noise
    score += np.random.randint(-2, 3)

    approved.append(1 if score >= 5 else 0)

df = pd.DataFrame({
    'age'              : age,
    'income'           : income,
    'loan_amount'      : loan_amount,
    'loan_term'        : loan_term,
    'credit_score'     : credit_score,
    'employment_years' : employment_years,
    'num_dependents'   : num_dependents,
    'existing_loans'   : existing_loans,
    'education'        : education,
    'property_area'    : property_area,
    'self_employed'    : self_employed,
    'married'          : married,
    'approved'         : approved   # ← TARGET: 1=Approved, 0=Rejected
})

os.makedirs('data', exist_ok=True)
df.to_csv('data/loan_data.csv', index=False)
print(f"Dataset created with {len(df)} rows!")
print(f"\nApproval Distribution:")
print(df['approved'].value_counts())
print(f"\nApproval Rate: {df['approved'].mean()*100:.1f}%")
print(df.head())