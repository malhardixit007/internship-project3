# 💳 Loan Approval Predictor using Machine Learning

> Predicting loan approval decisions using applicant financial data and multiple ML classification models.

---

## 📋 Project Details

| Field | Details |
|---|---|
| **Intern ID** | CITS5754 |
| **Full Name** | Malhar Dixit |
| **No. of Weeks** | 6 Weeks |
| **Project Name** | Loan Approval Predictor |
| **Project Scope** | Build and compare multiple ML classifiers to predict whether a loan application will be approved or rejected based on applicant profile |

---

## 📁 Project Structure
---

## 🧠 Models Used & Results

| Model | Accuracy | F1 Score | AUC Score |
|---|---|---|---|
| Logistic Regression | 88.00% | 0.8629 | 0.9465 |
| Decision Tree | 84.75% | 0.8190 | 0.9085 |
| Random Forest | 87.00% | 0.8531 | 0.9553 |
| XGBoost | 87.25% | 0.8579 | 0.9640 |
| Gradient Boosting | 88.25% | 0.8669 | 0.9622 |

✅ **Best Model: XGBoost** (Highest AUC = 0.9640)

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/malhardixit007/internship-project3.git
cd internship-project3
```

### 2. Create virtual environment
```bash
python -m venv venv --without-pip
venv\Scripts\activate
curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python get-pip.py
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate the dataset
```bash
python generate_data.py
```

### 5. Train all models
```bash
python main.py
```

### 6. Predict a new application
```bash
python src/predict.py
```

---

## 📊 Output Graphs

| Graph | Description |
|---|---|
| `model_comparison.png` | Accuracy, F1, and AUC comparison across all models |
| `confusion_matrix.png` | Predicted vs actual loan decisions |
| `roc_curve.png` | ROC curve for all models showing AUC scores |
| `feature_importance.png` | Most influential features in loan approval |
| `approval_distribution.png` | Actual vs predicted approval pie charts |

See the `output_images/` folder for all generated plots.

---

## 🔧 Features Used

| Feature | Description |
|---|---|
| `age` | Applicant age (21–65) |
| `income` | Annual income |
| `loan_amount` | Requested loan amount |
| `loan_term` | Repayment period in months |
| `credit_score` | Credit score (300–850) |
| `employment_years` | Years of employment |
| `num_dependents` | Number of dependents |
| `existing_loans` | Number of existing loans |
| `education` | Education level |
| `property_area` | Urban / Semiurban / Rural |
| `self_employed` | Whether self-employed |
| `married` | Marital status |
| `income_to_loan_ratio` | Engineered — income vs loan risk |
| `monthly_emi` | Engineered — estimated monthly payment |
| `emi_burden` | Engineered — EMI as % of monthly income |
| `debt_to_income` | Engineered — existing debt ratio |
| `credit_category` | Engineered — credit score bucket |

---

## 🏷️ Target Classes

| Label | Meaning |
|---|---|
| `0` | Loan Rejected ❌ |
| `1` | Loan Approved ✅ |

---

## 📦 Dependencies

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
imbalanced-learn
joblib
```

---

## 📸 Screenshots

See the `screenshots/` folder for:
- VS Code project structure
- Terminal training output
- Generated graph previews

---

## 📝 Documentation

This project builds a complete ML classification pipeline for loan approval prediction:

1. **Data Generation** — Simulates 2000 realistic loan applications with features including credit score, income, loan amount, employment history, and personal details. Approval labels are generated based on weighted scoring of key financial indicators.

2. **Feature Engineering** — Derives high-value financial ratios including income-to-loan ratio, monthly EMI estimate, EMI burden percentage, debt-to-income ratio, and credit score category buckets.

3. **Class Imbalance Handling** — Uses SMOTE (Synthetic Minority Over-sampling Technique) to balance the training set (43% approval rate → 50/50), ensuring the model does not develop bias toward rejection.

4. **Feature Scaling** — Applies StandardScaler to normalize all numeric features, which is especially important for Logistic Regression and distance-based models.

5. **Model Training** — Trains and compares 5 classifiers: Logistic Regression, Decision Tree, Random Forest, XGBoost, and Gradient Boosting. Best model selected by highest AUC score.

6. **Evaluation** — Generates confusion matrix, ROC curve, feature importance chart, model comparison bar chart, and approval distribution pie charts.

7. **Prediction** — The saved XGBoost model can classify any new loan application instantly with a confidence percentage.

---

## 👤 Author

**Malhar Dixit**
Intern — CODTECH  
GitHub: [@Malhar Dixit][(https://github.com/malhardixit007)]