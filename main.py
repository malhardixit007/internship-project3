# main.py
# Run this to execute the complete loan approval pipeline

from src.data_preprocessing import load_and_preprocess
from src.model import train_all_models, save_best_model
from src.evaluate import (plot_model_comparison, plot_confusion_matrix,
                           plot_roc_curve, plot_feature_importance,
                           plot_approval_distribution, print_report)

print("=" * 55)
print("   LOAN APPROVAL PREDICTOR — ML PIPELINE")
print("=" * 55)

# Step 1: Load and preprocess
X_train, X_test, y_train, y_test = load_and_preprocess('data/loan_data.csv')

# Step 2: Train all models
best_name, results = train_all_models(X_train, y_train, X_test, y_test)

# Step 3: Save best model
best_model = results[best_name]['model']
save_best_model(best_model)

# Step 4: Generate all plots
plot_model_comparison(results)
plot_confusion_matrix(y_test, results[best_name]['y_pred'], best_name)
plot_roc_curve(results, y_test)
plot_feature_importance(best_model, list(X_train.columns), best_name)
plot_approval_distribution(y_test, results[best_name]['y_pred'], best_name)
print_report(y_test, results[best_name]['y_pred'], best_name)

print("\n" + "=" * 55)
print(f"DONE! Best model: {best_name}")
print("Check output_images/ for all graphs")
print("=" * 55)