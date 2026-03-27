import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    RocCurveDisplay
)

def evaluate_model(model, X_test, y_test, model_name, output_dir):
    """Calculates metrics and plots confusion matrix and ROC curve."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    roc_auc = roc_auc_score(y_test, y_prob)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    metrics = {
        'Model': model_name,
        'ROC-AUC': roc_auc,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }
    
    print(f"\\n--- {model_name} ---")
    for k, v in metrics.items():
        if k != 'Model':
            print(f"{k}: {v:.4f}")
            
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{model_name}_confusion_matrix.png'))
    plt.close()
    
    # ROC Curve using RocCurveDisplay
    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title(f'{model_name} ROC Curve')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{model_name}_roc_curve.png'))
    plt.close()
    
    return metrics

def main():
    data_dir = os.path.join(os.path.dirname(__file__), '../data')
    models_dir = os.path.join(os.path.dirname(__file__), '../models')
    output_dir = os.path.join(os.path.dirname(__file__), '../outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    test_features_path = os.path.join(data_dir, 'X_test.csv')
    test_target_path = os.path.join(data_dir, 'y_test.csv')
    
    if not os.path.exists(test_features_path) or not os.path.exists(test_target_path):
        print("Test data not found. Please run train.py first.")
        return
        
    X_test = pd.read_csv(test_features_path)
    y_test = pd.read_csv(test_target_path)['Attrition']
    
    model_names = ['LogisticRegression', 'RandomForest', 'XGBoost']
    
    results = []
    best_roc = 0
    best_model_name = None
    
    for name in model_names:
        model_path = os.path.join(models_dir, f'{name}.pkl')
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            metrics = evaluate_model(model, X_test, y_test, name, output_dir)
            results.append(metrics)
            
            if metrics['ROC-AUC'] > best_roc:
                best_roc = metrics['ROC-AUC']
                best_model_name = name
    
    # Save comparison table
    if results:
        results_df = pd.DataFrame(results)
        results_df.to_csv(os.path.join(output_dir, 'model_comparison.csv'), index=False)
        print("\\nModel Comparison:")
        print(results_df.to_string(index=False))
        print(f"\\nBest Model based on ROC-AUC: {best_model_name}")

if __name__ == "__main__":
    main()
