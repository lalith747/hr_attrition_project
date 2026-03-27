import os
import sys

# Add src to path so joblib can find preprocessing module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="HR Attrition Predictor", page_icon="💎", layout="wide", initial_sidebar_state="expanded")

# Premium Custom CSS
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    /* Main background */
    .stApp {
        background-color: #0a0e17;
        color: #e2e8f0;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
    
    /* Titles */
    .main-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #0ea5e9, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
        padding-bottom: 0px;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #94a3b8;
        font-weight: 300;
        margin-top: -10px;
        margin-bottom: 2rem;
    }
    
    /* Metrics */
    div[data-testid="stMetricValue"] {
        font-size: 4rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #fbbf24, #f59e0b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 1.2rem !important;
        color: #94a3b8 !important;
    }
    
    /* Card-like containers for visuals */
    .css-1r6slb0 e1tzin5v2 {
        background-color: #1e293b;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #3b82f6, #2563eb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.5);
    }
    
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    models_dir = os.path.join(os.path.dirname(__file__), '../models')
    data_dir = os.path.join(os.path.dirname(__file__), '../data')
    
    model_path = os.path.join(models_dir, 'XGBoost.pkl')
    model_pipeline = joblib.load(model_path)
    
    fe = model_pipeline.named_steps['feature_engineer']
    preprocessor = model_pipeline.named_steps['preprocessor']
    classifier = model_pipeline.named_steps['classifier']
    
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
    return model_pipeline, fe, preprocessor, classifier, X_test

def get_feature_names(preprocessor, X_test_transformed):
    try:
        feature_names = preprocessor.get_feature_names_out()
        feature_names = [f.split('__')[-1] for f in feature_names]
    except AttributeError:
        feature_names = [f"Feature_{i}" for i in range(X_test_transformed.shape[1])]
    return feature_names

def main():
    st.markdown('<p class="main-title">HR Intelligence</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Advanced Attrition Modeling & Explainable AI Workspace</p>', unsafe_allow_html=True)

    try:
        model_pipeline, fe, preprocessor, classifier, X_test = load_assets()
    except Exception as e:
        st.error(f"Error loading models or data. Please ensure you have run the training script. Details: {e}")
        return

    # --- Sidebar ---
    st.sidebar.markdown("### 🎛️ Employee Details")
    
    emp_idx = st.sidebar.selectbox("Test Subject Index", options=range(len(X_test)), index=0, help="Select a random employee from the Hold-out set.")
    emp_data = X_test.iloc[[emp_idx]].copy()
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔧 Modify Parameters")
    
    with st.sidebar.form("emp_form"):
        age = st.number_input("Age", value=int(emp_data['Age'].values[0]))
        monthly_income = st.number_input("Monthly Income ($)", value=int(emp_data['MonthlyIncome'].values[0]), step=500)
        overtime = st.selectbox("OverTime", options=['Yes', 'No'], index=0 if emp_data['OverTime'].values[0]=='Yes' else 1)
        job_satisfaction = st.slider("Job Satisfaction (1 = Low, 4 = High)", 1, 4, int(emp_data['JobSatisfaction'].values[0]))
        years_at_company = st.number_input("Years At Company", value=int(emp_data['YearsAtCompany'].values[0]))
        total_working_years = st.number_input("Total Working Years", value=int(emp_data['TotalWorkingYears'].values[0]))
        
        submitted = st.form_submit_button("Predict & Analyze")

    if submitted:
        emp_data['Age'] = age
        emp_data['MonthlyIncome'] = monthly_income
        emp_data['OverTime'] = overtime
        emp_data['JobSatisfaction'] = job_satisfaction
        emp_data['YearsAtCompany'] = years_at_company
        emp_data['TotalWorkingYears'] = total_working_years

    # --- Main Content ---
    
    # 1. Prediction Probabilities
    prob = model_pipeline.predict_proba(emp_data)[0][1]
    
    col1, col2 = st.columns([1, 2.5])
    
    with col1:
        st.markdown("### ⚡ AI Prediction")
        
        if prob > 0.5:
            st.error("🚨 HIGH FLIGHT RISK")
            st.metric(label="Likelihood to Leave", value=f"{prob:.1%}")
            st.markdown("This employee is highly susceptible to churn. Intervention is recommended.")
        else:
            st.success("✅ LOW FLIGHT RISK")
            st.metric(label="Likelihood to Leave", value=f"{prob:.1%}")
            st.markdown("This employee shows stable retention signals.")
            
        st.markdown("---")
        st.markdown("#### Baseline Features")
        st.dataframe(emp_data[['Age', 'MonthlyIncome', 'OverTime', 'Department', 'JobRole']].T, use_container_width=True)

    with col2:
        st.markdown("### 🔍 Risk Drivers (SHAP Explanation)")
        
        # Calculate Local SHAP
        with st.spinner("Calculating SHAP topology..."):
            X_test_fe = fe.transform(emp_data)
            X_test_transformed = preprocessor.transform(X_test_fe)
            feature_names = get_feature_names(preprocessor, X_test_transformed)
            X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=feature_names)
            
            explainer = shap.TreeExplainer(classifier)
            shap_values = explainer(X_test_transformed_df)
            
            # Thematic SHAP plotting
            plt.style.use('dark_background')
            fig = plt.figure(figsize=(10, 5), facecolor='#0a0e17')
            ax = fig.add_subplot(111)
            ax.set_facecolor('#0a0e17')
            
            shap.plots.waterfall(shap_values[0], show=False, max_display=10)
            
            # Additional transparent background enforcement
            fig.patch.set_alpha(0.0)
            ax.patch.set_alpha(0.0)
            st.pyplot(fig)
            plt.close()

    st.markdown("---")
    
    # Analytics Expandable panel
    with st.expander("📊 Global Organization Risk Analysis (Test Set Top 10)"):
        probs = model_pipeline.predict_proba(X_test)[:, 1]
        risk_df = X_test.copy()
        risk_df['Risk Factor'] = np.round(probs * 100, 1)
        
        top_risk = risk_df.sort_values(by='Risk Factor', ascending=False).head(10)
        
        def color_risk(val):
            color = '#ef4444' if val > 50 else '#22c55e'
            return f'color: {color}; font-weight: bold'
            
        st.dataframe(
            top_risk[['Age', 'Department', 'JobRole', 'MonthlyIncome', 'OverTime', 'Risk Factor']].style.map(color_risk, subset=['Risk Factor']),
            use_container_width=True,
            hide_index=True
        )

if __name__ == "__main__":
    main()
