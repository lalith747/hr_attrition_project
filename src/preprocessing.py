import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

def load_data(filepath: str) -> pd.DataFrame:
    """Load the dataset from the specified filepath."""
    return pd.read_csv(filepath)

def perform_eda(df: pd.DataFrame, output_dir: str = "outputs"):
    """
    Perform Exploratory Data Analysis and save plots to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Class imbalance
    plt.figure(figsize=(6, 4))
    sns.countplot(x='Attrition', data=df)
    plt.title('Attrition Class Distribution')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'class_imbalance.png'))
    plt.close()
    
    # 2. Correlation heatmap
    plt.figure(figsize=(12, 10))
    # Select only numeric
    numeric_df = df.select_dtypes(include=[np.number])
    cols_to_drop = [c for c in ['EmployeeCount', 'StandardHours', 'EmployeeNumber'] if c in numeric_df.columns]
    numeric_df = numeric_df.drop(columns=cols_to_drop)
    # Target correlation if Attrition is mapped
    if 'Attrition' in df.columns:
        numeric_df['Attrition_num'] = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
        
    sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()
    
    # 3. Feature distributions
    features_to_plot = ['Age', 'MonthlyIncome', 'YearsAtCompany', 'TotalWorkingYears']
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for idx, feature in enumerate(features_to_plot):
        if feature in df.columns:
            ax = axes[idx//2, idx%2]
            sns.histplot(data=df, x=feature, hue='Attrition', kde=True, ax=ax)
            ax.set_title(f'{feature} Distribution by Attrition')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_distributions.png'))
    plt.close()

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom scikit-learn transformer to add engineered features.
    """
    def __init__(self):
        # Determine features that will be added
        self.new_cols = ['OverTime_x_JobSatisfaction', 'CompanyTenureRatio']
        
    def fit(self, X: pd.DataFrame, y=None):
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        
        # Interaction feature: OverTime and JobSatisfaction
        if 'OverTime' in X_out.columns and 'JobSatisfaction' in X_out.columns:
            overtime_map = {'Yes': 1, 'No': 0}
            overtime_num = X_out['OverTime'].map(overtime_map).fillna(0)
            X_out['OverTime_x_JobSatisfaction'] = overtime_num * X_out['JobSatisfaction']
            
        # Tenure-based feature: Ratio of years at company to total working years
        if 'YearsAtCompany' in X_out.columns and 'TotalWorkingYears' in X_out.columns:
            X_out['CompanyTenureRatio'] = X_out['YearsAtCompany'] / (X_out['TotalWorkingYears'] + 1e-5)
            
        return X_out

def get_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Creates and returns a scikit-learn ColumnTransformer.
    Dynamically identifies numeric and categorical columns.
    """
    # Columns to drop entirely during preprocessing
    cols_to_drop = ['EmployeeCount', 'StandardHours', 'EmployeeNumber', 'Over18']
    
    # After FeatureEngineer runs, we will have new columns
    # We must construct a preprocessor that knows about base columns + new columns
    X_dummy = FeatureEngineer().transform(X_train[:1])
    
    numeric_cols = X_dummy.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_dummy.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Remove cols to drop and target if present
    for col in cols_to_drop + ['Attrition']:
        if col in numeric_cols:
            numeric_cols.remove(col)
        if col in categorical_cols:
            categorical_cols.remove(col)
            
    # Pipelines for processing
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')), # Handle any missing values
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='drop' # Drop columns not explicitly processed (like 'EmployeeCount')
    )
    
    return preprocessor

if __name__ == "__main__":
    # Test block for running locally
    data_path = os.path.join(os.path.dirname(__file__), '../data/WA_Fn-UseC_-HR-Employee-Attrition.csv')
    if os.path.exists(data_path):
        df = load_data(data_path)
        print("Data loaded successfully. Shape:", df.shape)
        print("Performing EDA...")
        perform_eda(df, output_dir=os.path.join(os.path.dirname(__file__), '../outputs'))
        print("EDA completed. Output plots saved in 'outputs' folder.")
    else:
        print(f"Dataset not found at {data_path}")
