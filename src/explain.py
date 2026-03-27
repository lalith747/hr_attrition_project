import os
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

def main():
    data_dir = os.path.join(os.path.dirname(__file__), '../data')
    models_dir = os.path.join(os.path.dirname(__file__), '../models')
    output_dir = os.path.join(os.path.dirname(__file__), '../outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    test_features_path = os.path.join(data_dir, 'X_test.csv')
    test_target_path = os.path.join(data_dir, 'y_test.csv')
    
    if not os.path.exists(test_features_path):
        print("Test data not found.")
        return
        
    X_test = pd.read_csv(test_features_path)
    
    model_path = os.path.join(models_dir, 'XGBoost.pkl')
    if not os.path.exists(model_path):
        print(f"XGBoost model not found at {model_path}.")
        return
        
    model_pipeline = joblib.load(model_path)
    
    # The pipeline is: FeatureEngineer -> ColumnTransformer -> SMOTE -> XGBClassifier
    # To use SHAP properly we need the transformed feature names and the final classifier
    
    fe = model_pipeline.named_steps['feature_engineer']
    preprocessor = model_pipeline.named_steps['preprocessor']
    classifier = model_pipeline.named_steps['classifier']
    
    # Transform X_test to get the feature matrix that goes into the classifier
    # ImbPipeline skips SMOTE during transform()
    X_test_fe = fe.transform(X_test)
    X_test_transformed = preprocessor.transform(X_test_fe)
    
    # Get feature names from the preprocessor
    # ColumnTransformer get_feature_names_out requires sklearn 1.0+
    try:
        feature_names = preprocessor.get_feature_names_out()
        # Clean up feature names (they often have 'num__' or 'cat__' prefixes)
        feature_names = [f.split('__')[-1] for f in feature_names]
    except AttributeError:
        # Fallback if get_feature_names_out is not available
        feature_names = [f"Feature_{i}" for i in range(X_test_transformed.shape[1])]
        
    X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=feature_names)
    
    # Initialize TreeExplainer for XGBoost
    # Using TreeExplainer is fast and accurate for tree-based models
    explainer = shap.TreeExplainer(classifier)
    
    # Calculate SHAP values
    shap_values = explainer(X_test_transformed_df)
    
    # SHAP Global Explanations (Beeswarm plot)
    plt.figure()
    shap.plots.beeswarm(shap_values, show=False)
    plt.title('SHAP Global Feature Importance (XGBoost)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shap_beeswarm.png'))
    plt.close()
    
    # SHAP Local Explanations (Waterfall plot for individual prediction)
    # Pick a high risk individual as an example
    preds_prob = classifier.predict_proba(X_test_transformed_df)[:, 1]
    high_risk_idx = np.argmax(preds_prob)
    
    plt.figure()
    shap.plots.waterfall(shap_values[high_risk_idx], show=False)
    plt.title(f'SHAP Local Explanation for High Risk Employee (Prob: {preds_prob[high_risk_idx]:.2f})')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shap_waterfall.png'))
    plt.close()
    
    print("SHAP explanations generated and saved to outputs folder.")

if __name__ == "__main__":
    main()
