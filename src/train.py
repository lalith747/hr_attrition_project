import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score
from preprocessing import load_data, FeatureEngineer, get_preprocessor

def main():
    data_path = os.path.join(os.path.dirname(__file__), '../data/WA_Fn-UseC_-HR-Employee-Attrition.csv')
    df = load_data(data_path)
    
    # Map target
    if df['Attrition'].dtype == 'object':
        df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
    
    X = df.drop(columns=['Attrition'])
    y = df['Attrition']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Get preprocessor dynamically using train data
    preprocessor = get_preprocessor(X_train)
    
    # Define models to train
    models = {
        'LogisticRegression': {
            'model': LogisticRegression(max_iter=2000, random_state=42),
            'params': {
                'classifier__C': [0.01, 0.1, 1, 10, 100]
            }
        },
        'RandomForest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'classifier__n_estimators': [100, 200, 300],
                'classifier__max_depth': [None, 5, 10],
                'classifier__min_samples_split': [2, 5, 10]
            }
        },
        'XGBoost': {
            'model': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
            'params': {
                'classifier__n_estimators': [100, 200, 300],
                'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
                'classifier__max_depth': [3, 5, 7]
            }
        }
    }
    
    best_models = {}
    
    for model_name, config in models.items():
        print(f"\\nTraining {model_name}...")
        
        # ImbPipeline correctly handles SMOTE during CV
        pipeline = ImbPipeline(steps=[
            ('feature_engineer', FeatureEngineer()),
            ('preprocessor', preprocessor),
            ('smote', SMOTE(random_state=42)),
            ('classifier', config['model'])
        ])
        
        # Use RandomizedSearchCV for hyperparameter tuning targeting ROC-AUC
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=config['params'],
            n_iter=10, # Keep it small for speed but enough to illustrate
            cv=5,
            scoring='roc_auc',
            n_jobs=-1,
            random_state=42
        )
        
        search.fit(X_train, y_train)
        
        print(f"Best params for {model_name}: {search.best_params_}")
        print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
        
        best_models[model_name] = search.best_estimator_
        
        # Save model
        model_path = os.path.join(os.path.dirname(__file__), f'../models/{model_name}.pkl')
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(search.best_estimator_, model_path)
    
    # Save the split data for later evaluation/explanation
    data_out_dir = os.path.join(os.path.dirname(__file__), '../data')
    X_train.to_csv(os.path.join(data_out_dir, 'X_train.csv'), index=False)
    y_train.to_csv(os.path.join(data_out_dir, 'y_train.csv'), index=False)
    X_test.to_csv(os.path.join(data_out_dir, 'X_test.csv'), index=False)
    y_test.to_csv(os.path.join(data_out_dir, 'y_test.csv'), index=False)
    print("\\nModels trained and saved. Split datasets saved to data/ directory.")

if __name__ == "__main__":
    main()
