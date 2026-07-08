# src/evaluate.py
# Generates all evaluation plots for loan approval model

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_curve, auc, precision_recall_curve)

os.makedirs('output_images', exist_ok=True)
CLASS_NAMES = ['Rejected', 'Approved']

def plot_model_comparison(results):
    """Bar chart comparing Accuracy, F1, and AUC across models"""
    names      = list(results.keys())
    accuracies = [results[n]['accuracy'] for n in names]
    f1s        = [results[n]['f1'] * 100 for n in names]
    aucs       = [results[n]['auc'] * 100 for n in names]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - width, accuracies, width, label='Accuracy %', color='#4C72B0')
    ax.bar(x,         f1s,        width, label='F1 Score %', color='#55A868')
    ax.bar(x + width, aucs,       width, label='AUC %',      color='#DD8452')

    ax.set_ylabel('Score (%)')
    ax.set_title('Model Comparison — Accuracy, F1, AUC')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.legend()
    ax.set_ylim(0, 115)

    for bars in ax.containers:
        ax.bar_label(bars, fmt='%.1f', padding=2, fontsize=8)

    plt.tight_layout()
    plt.savefig('output_images/model_comparison.png', dpi=150)
    plt.close()
    print("Saved: model_comparison.png")

def plot_confusion_matrix(y_test, y_pred, model_name):
    """Confusion matrix heatmap"""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES,
                linewidths=1, linecolor='white')
    plt.title(f'Confusion Matrix — {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig('output_images/confusion_matrix.png', dpi=150)
    plt.close()
    print("Saved: confusion_matrix.png")

def plot_roc_curve(results, y_test):
    """ROC curve for all models"""
    plt.figure(figsize=(9, 7))

    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        roc_auc     = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2,
                 label=f'{name} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve — All Models')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('output_images/roc_curve.png', dpi=150)
    plt.close()
    print("Saved: roc_curve.png")

def plot_feature_importance(model, feature_names, model_name):
    """Feature importance for tree-based models"""
    if not hasattr(model, 'feature_importances_'):
        print(f"Skipping feature importance for {model_name}")
        return

    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(indices)),
            importances[indices], color='steelblue')
    plt.xticks(range(len(indices)),
               [feature_names[i] for i in indices],
               rotation=45, ha='right')
    plt.title(f'Feature Importances — {model_name}')
    plt.tight_layout()
    plt.savefig('output_images/feature_importance.png', dpi=150)
    plt.close()
    print("Saved: feature_importance.png")

def plot_approval_distribution(y_test, y_pred, model_name):
    """Actual vs predicted approval distribution"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].pie(
        [list(y_test).count(0), list(y_test).count(1)],
        labels=CLASS_NAMES, autopct='%1.1f%%',
        colors=['#FF6B6B', '#4ECDC4'], startangle=90
    )
    axes[0].set_title('Actual Distribution')

    axes[1].pie(
        [list(y_pred).count(0), list(y_pred).count(1)],
        labels=CLASS_NAMES, autopct='%1.1f%%',
        colors=['#FF6B6B', '#4ECDC4'], startangle=90
    )
    axes[1].set_title(f'Predicted — {model_name}')

    plt.suptitle('Loan Approval Distribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('output_images/approval_distribution.png', dpi=150)
    plt.close()
    print("Saved: approval_distribution.png")

def print_report(y_test, y_pred, model_name):
    print(f"\n--- Classification Report: {model_name} ---")
    print(classification_report(y_test, y_pred,
                                target_names=CLASS_NAMES))