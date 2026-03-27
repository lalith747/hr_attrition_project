# HR Attrition Prediction Project

## Business Problem
High employee turnover (attrition) results in increased recruitment costs, loss of knowledge, and reduced productivity. The objective of this project is to develop an explainable machine learning model to predict employee attrition using the IBM HR Analytics Employee Attrition & Performance dataset. We also aim to identify the key risk factors that lead to an employee leaving, empowering HR with actionable insights.

## Approach
1. **Data Preprocessing**: Feature engineering (e.g., tenure ratio, interaction terms), categorical encoding, scaling, and EDA.
2. **Model Training**: Training Logistic Regression, Random Forest, and XGBoost using `RandomizedSearchCV` to optimize for ROC-AUC. `SMOTE` is used within a scikit-learn pipeline to handle target imbalance.
3. **Evaluation**: Models are evaluated on ROC-AUC, Precision, Recall, F1-Score, and Confusion Matrix metrics.
4. **Explainability**: Utilized SHAP (SHapley Additive exPlanations) to interpret the XGBoost model globally (beeswarm plot) and locally (waterfall plots for individual prediction).
5. **Deployment**: Developed an interactive Streamlit dashboard allowing users to input employee features, view attrition probabilities, and understand local SHAP explanations.

## Project Structure
- `data/`: Contains raw dataset and test/train splits.
- `src/`: Core Python modules (`preprocessing.py`, `train.py`, `evaluate.py`, `explain.py`).
- `app/`: Streamlit Web App (`streamlit_app.py`).
- `models/`: Persisted trained machine learning pipelines.
- `outputs/`: Evaluation plots, comparisons, and SHAP visualizations.

## Setup and Running Locally

1. **Install Setup**
   Ensure Python 3.9+ is installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run ML Pipeline**
   ```bash
   # Generates EDA plots and tests preprocessing
   python src/preprocessing.py
   
   # Trains models and saves them to models/
   python src/train.py
   
   # Evaluates model performance and saves plots to outputs/
   python src/evaluate.py
   
   # Generates SHAP explanation plots and saves to outputs/
   python src/explain.py
   ```

3. **Launch the Dashboard**
   ```bash
   streamlit run app/streamlit_app.py
   ```

## Key Insights
- **Interpretability via SHAP**: The dashboard provides transparent reasoning behind why a particular employee might leave.
- **Top At-Risk Employees**: Proactively identifying employees who are at highest risk allows HR to focus retention strategies cost-effectively.
