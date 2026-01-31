import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, accuracy_score, precision_score, 
    recall_score, f1_score
)
from xgboost import XGBClassifier

# Set page config
st.set_page_config(
    page_title="🧠 Stroke Risk Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3em;
        color: #e74c3c;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #e74c3c;
    }
    </style>
""", unsafe_allow_html=True)

# ==================== DATA LOADING & PREPROCESSING ====================
@st.cache_resource
def load_and_prepare_data():
    """Load and preprocess stroke dataset"""
    # Load data
    df = pd.read_csv(r"healthcare-dataset-stroke-data.csv")
    
    # Drop missing values
    df = df.dropna()
    
    # Encode categorical variables
    encoder = LabelEncoder()
    df['gender'] = encoder.fit_transform(df['gender'])
    df['ever_married'] = encoder.fit_transform(df['ever_married'])
    df['work_type'] = encoder.fit_transform(df['work_type'])
    df['Residence_type'] = encoder.fit_transform(df['Residence_type'])
    df['smoking_status'] = encoder.fit_transform(df['smoking_status'])
    
    # Drop ID column
    df = df.drop(columns=['id'])
    
    # Remove outliers using IQR method
    df_clean = df.copy()
    for col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
    
    df = df_clean.reset_index(drop=True)
    
    return df

@st.cache_resource
def train_model(df):
    """Train XGBoost model"""
    # Prepare features and target
    X = df.drop('stroke', axis=1)
    y = df['stroke']
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train XGBoost model
    model = XGBClassifier(
        objective='binary:logistic',
        base_score=0.5,
        max_depth=6,
        learning_rate=0.1,
        n_estimators=100,
        random_state=42,
        verbose=0
    )
    model.fit(X_train, y_train)
    
    return model, X_train, X_val, y_train, y_val, X

# ==================== MAIN APP ====================

st.markdown("<div class='main-header'>🧠 Stroke Risk Prediction System</div>", unsafe_allow_html=True)

# Sidebar navigation
st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio(
    "Select Page:",
    ["🔮 Make Prediction", "📊 Model Performance", "📈 Data Analysis", "🧠 SHAP Analysis"]
)

# Load data and train model
with st.spinner("🔄 Loading and preparing data..."):
    df = load_and_prepare_data()
    model, X_train, X_val, y_train, y_val, X_full = train_model(df)

# ==================== PAGE 1: MAKE PREDICTION ====================
if page == "🔮 Make Prediction":
    st.header("🔮 Make Prediction")
    st.markdown("Enter patient data to assess stroke risk")
    
    st.subheader("📝 Patient Information")
    
    # Get feature names
    feature_names = X_full.columns.tolist()
    
    # Create input form
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.slider("Age", min_value=0, max_value=100, value=50, label_visibility="collapsed", key="age")
        st.write("**Age**")
    
    with col2:
        hypertension = st.radio("Hypertension", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes", 
                               horizontal=True, label_visibility="collapsed", key="hyp")
        st.write("**Hypertension**")
    
    with col3:
        heart_disease = st.radio("Heart Disease", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes",
                                horizontal=True, label_visibility="collapsed", key="heart")
        st.write("**Heart Disease**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        avg_glucose = st.slider("Avg Glucose Level", min_value=0, max_value=300, value=150, label_visibility="collapsed", key="glucose")
        st.write("**Avg Glucose**")
    
    with col2:
        bmi = st.slider("BMI", min_value=10.0, max_value=50.0, value=25.0, step=0.1, label_visibility="collapsed", key="bmi")
        st.write("**BMI**")
    
    with col3:
        gender = st.selectbox("Gender", options=[0, 1, 2], format_func=lambda x: ["Female", "Male", "Other"][x],
                             label_visibility="collapsed", key="gender")
        st.write("**Gender**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        ever_married = st.radio("Ever Married", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes",
                               horizontal=True, label_visibility="collapsed", key="married")
        st.write("**Ever Married**")
    
    with col2:
        work_type = st.selectbox("Work Type", options=[0, 1, 2, 3, 4], 
                                format_func=lambda x: ["Govt_job", "Never_worked", "Private", "Self-employed", "Children"][x],
                                label_visibility="collapsed", key="work")
        st.write("**Work Type**")
    
    with col3:
        residence = st.radio("Residence Type", options=[0, 1], format_func=lambda x: "Rural" if x == 0 else "Urban",
                            horizontal=True, label_visibility="collapsed", key="residence")
        st.write("**Residence**")
    
    smoking = st.selectbox("Smoking Status", options=[0, 1, 2, 3],
                          format_func=lambda x: ["Never_smoked", "Formerly_smoked", "Smokes", "Unknown"][x],
                          label_visibility="collapsed", key="smoking")
    st.write("**Smoking Status**")
    
    st.divider()
    
    # Prediction button
    if st.button("🔍 Predict Stroke Risk", use_container_width=True, key="predict_btn"):
        # Create patient data in correct order
        patient_data = pd.DataFrame({
            'age': [age],
            'hypertension': [hypertension],
            'heart_disease': [heart_disease],
            'avg_glucose_level': [avg_glucose],
            'bmi': [bmi],
            'gender': [gender],
            'ever_married': [ever_married],
            'work_type': [work_type],
            'Residence_type': [residence],
            'smoking_status': [smoking]
        })
        
        # Ensure column order matches training data
        patient_data = patient_data[X_full.columns]
        
        # Get prediction
        pred = model.predict(patient_data)[0]
        proba = model.predict_proba(patient_data)[0, 1]
        
        st.divider()
        st.subheader("📋 Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                "🎯 Stroke Risk",
                f"{proba:.1%}",
                delta=f"{'⚠️ HIGH RISK' if pred == 1 else '✅ LOW RISK'}"
            )
        
        with col2:
            st.metric(
                "Prediction",
                f"{'STROKE' if pred == 1 else 'NO STROKE'}",
                delta=f"{'Needs Medical Attention' if pred == 1 else 'Safe'}"
            )
        
        # Risk assessment
        if proba > 0.7:
            st.error("🚨 **HIGH RISK** - Patient should undergo immediate medical evaluation")
        elif proba > 0.5:
            st.warning("⚠️ **MODERATE RISK** - Recommend further medical assessment")
        else:
            st.success("✅ **LOW RISK** - Continue regular health monitoring")
        
        # Feature importance
        st.subheader("🎯 Key Risk Factors for This Patient")
        
        importance = model.feature_importances_
        feature_imp_df = pd.DataFrame({
            'Feature': X_full.columns,
            'Importance': importance
        }).sort_values('Importance', ascending=False).head(8)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=feature_imp_df, x='Importance', y='Feature', palette='RdYlGn_r', ax=ax)
        ax.set_title("Top Risk Factors", fontsize=14, fontweight='bold')
        ax.set_xlabel("Feature Importance")
        st.pyplot(fig)

# ==================== PAGE 2: MODEL PERFORMANCE ====================
elif page == "📊 Model Performance":
    st.header("📊 Model Performance")
    
    # Get predictions
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    
    st.subheader("📈 Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accuracy", f"{accuracy:.4f}")
    with col2:
        st.metric("Precision", f"{precision:.4f}")
    with col3:
        st.metric("Recall", f"{recall:.4f}")
    with col4:
        st.metric("F1-Score", f"{f1:.4f}")
    
    # Confusion Matrix
    st.subheader("🎯 Confusion Matrix")
    cm = confusion_matrix(y_val, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
    
    # ROC Curve
    st.subheader("📊 ROC Curve")
    fpr, tpr, _ = roc_curve(y_val, y_proba)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', label='Random Baseline', linewidth=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    
    # Classification Report
    st.subheader("📋 Classification Report")
    st.text(classification_report(y_val, y_pred))

# ==================== PAGE 3: DATA ANALYSIS ====================
elif page == "📈 Data Analysis":
    st.header("📈 Data Analysis & Visualization")
    
    st.subheader("📊 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 8))
    correlation = df.corr()
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)
    
    st.subheader("📈 Feature Distributions")
    
    # Select feature to visualize
    col1, col2 = st.columns(2)
    
    with col1:
        selected_feature = st.selectbox("Select Feature", options=df.columns.tolist(), key="feature_select")
    
    with col2:
        plot_type = st.radio("Plot Type", options=["Histogram", "Box Plot"], horizontal=True, key="plot_type")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    if plot_type == "Histogram":
        sns.histplot(df[selected_feature], kde=True, ax=ax)
        ax.set_title(f"Distribution of {selected_feature}")
    else:
        sns.boxplot(df[selected_feature], ax=ax)
        ax.set_title(f"Box Plot of {selected_feature}")
    
    st.pyplot(fig)
    
    st.subheader("📊 Dataset Summary")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", len(df))
    with col2:
        st.metric("Stroke Cases", (df['stroke'] == 1).sum())
    with col3:
        st.metric("Healthy Cases", (df['stroke'] == 0).sum())
    with col4:
        st.metric("Stroke Rate", f"{(df['stroke'] == 1).sum() / len(df) * 100:.1f}%")
    
    st.subheader("📋 Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ==================== PAGE 4: SHAP ANALYSIS ====================
elif page == "🧠 SHAP Analysis":
    st.header("🧠 SHAP Explainability Analysis")
    st.markdown("Understand model predictions through SHAP (SHapley Additive exPlanations) values")
    
    with st.spinner("⏳ Computing SHAP values (this may take a moment)..."):
        # Use sample for faster computation
        sample_size = min(300, len(X_val))
        X_sample = X_val.iloc[:sample_size]
        
        # Create SHAP explainer
        explainer = shap.Explainer(model, X_train.iloc[:300])
        shap_values = explainer(X_sample)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 SHAP Summary Plot (Bar)")
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
        st.pyplot(fig)
    
    with col2:
        st.subheader("🎨 SHAP Summary Plot (Beeswarm)")
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, show=False)
        st.pyplot(fig)
    
    st.subheader("🔍 SHAP Force Plot - Individual Prediction")
    
    instance_idx = st.slider(
        "Select patient instance:",
        min_value=0,
        max_value=len(X_sample) - 1,
        value=0
    )
    
    fig = shap.force_plot(
        explainer.expected_value,
        shap_values.values[instance_idx],
        X_sample.iloc[instance_idx]
    )
    st.components.v1.html(shap.getjs() + fig.html(), height=300)
    
    st.subheader("📈 SHAP Dependence Plots")
    
    # Get top features
    top_features = sorted(
        range(len(shap_values.values[0])),
        key=lambda i: abs(shap_values.values[i]).mean(),
        reverse=True
    )[:4]
    
    cols = st.columns(2)
    for idx, feat_idx in enumerate(top_features):
        with cols[idx % 2]:
            fig, ax = plt.subplots(figsize=(8, 5))
            shap.dependence_plot(feat_idx, shap_values.values, X_sample, show=False)
            st.pyplot(fig)

st.sidebar.divider()
st.sidebar.info("""
### 📌 About This App
**Stroke Risk Predictor** uses machine learning to assess stroke risk based on patient health metrics.

**Features:**
- 🤖 XGBoost prediction model
- 🧠 SHAP explainability analysis
- 📊 Comprehensive performance metrics
- 📈 Data visualization & EDA
- ✅ Real healthcare dataset
""")
