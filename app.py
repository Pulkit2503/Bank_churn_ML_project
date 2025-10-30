# Streamlit GUI Application with INR Currency
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Bank Churn Predictor - INR",
    page_icon="🏦",
    layout="centered"
)

# Load model
@st.cache_resource
def load_models():
    model = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    results = joblib.load('model_results.pkl')
    return model, scaler, results

model, scaler, results_df = load_models()

# Header
st.title("🏦 Indian Bank Customer Churn Prediction")
st.markdown("Predict if a customer will leave the bank using **Machine Learning** (INR Currency)")

# Sidebar
st.sidebar.header("Project Info")
st.sidebar.info("""
**7 Algorithms Used:**
- Logistic Regression
- K-Nearest Neighbors  
- Decision Tree
- Random Forest
- Naive Bayes
- SVM
- Gradient Boosting
""")


st.sidebar.dataframe(results_df[['Algorithm', 'Accuracy']])

# Main input form
st.header("📊 Enter Customer Details (INR)")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.slider("Credit Score", 300, 850, 650)
    age = st.slider("Age", 18, 80, 35)
    tenure = st.slider("Tenure (years)", 0, 10, 3)
    balance = st.number_input("Account Balance (₹)", 0, 2000000, 500000, step=10000, format="%d")

with col2:
    num_products = st.slider("Number of Products", 1, 4, 2)
    has_credit_card = st.selectbox("Has Credit Card?", ["No", "Yes"])
    is_active = st.selectbox("Is Active Member?", ["No", "Yes"])
    salary = st.number_input("Estimated Salary (₹)", 0, 15000000, 5000000, step=100000, format="%d")

# Convert inputs
has_credit_card = 1 if has_credit_card == "Yes" else 0
is_active = 1 if is_active == "Yes" else 0

# Display current inputs
st.subheader("📋 Customer Profile Summary")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Credit Score", credit_score)
with col2:
    st.metric("Age", f"{age} years")
with col3:
    st.metric("Balance", f"₹{balance:,}")
with col4:
    st.metric("Salary", f"₹{salary:,}")

# Prediction
if st.button("🎯 Predict Churn Risk", type="primary"):
    # Prepare features
    features = np.array([[credit_score, age, tenure, balance, num_products, 
                         has_credit_card, is_active, salary]])
    
    # Scale and predict
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]
    
    # Display results
    st.header("📈 Prediction Results")
    
    # Create result columns
    result_col1, result_col2 = st.columns(2)
    
    with result_col1:
        if prediction == 1:
            st.error(f"🚨 HIGH RISK: Customer will LEAVE")
            st.metric("Churn Probability", f"{probability[1]*100:.2f}%")
        else:
            st.success(f"✅ LOW RISK: Customer will STAY")  
            st.metric("Churn Probability", f"{probability[1]*100:.2f}%")
    
    with result_col2:
        if prediction == 1:
            st.warning("**Recommendation:** Offer retention benefits, personal account manager, premium services")
        else:
            st.info("**Recommendation:** Maintain current service, cross-sell products")
    
    # Probability chart
    st.subheader("Probability Distribution")
    chart_data = pd.DataFrame({
        'Status': ['Stay', 'Leave'],
        'Probability': [probability[0]*100, probability[1]*100]
    })
    
    st.bar_chart(chart_data.set_index('Status'))
    
    # Risk analysis
    st.subheader("🔍 Risk Analysis")
    if probability[1] > 0.7:
        st.error("**High Risk Category** - Immediate action required")
    elif probability[1] > 0.4:
        st.warning("**Medium Risk Category** - Monitor closely")
    else:
        st.success("**Low Risk Category** - Stable customer")

# Footer
st.markdown("---")
st.markdown("**Indian Bank ML Project** | 7 Classification Algorithms | Hyperparameter Tuning | INR Currency")

# Add this section to your existing app.py, preferably in the sidebar

# In the sidebar section, add:
st.sidebar.header("📊 Model Performance")
st.sidebar.dataframe(results_df[['Algorithm', 'Accuracy', 'F1-Score']].head(5))

st.sidebar.header("🎯 Best Model Info")
st.sidebar.write(f"**Algorithm:** {best_model_name}")
st.sidebar.write(f"**Accuracy:** {best_accuracy:.4f}")
st.sidebar.write(f"**F1-Score:** {results_df.iloc[0]['F1-Score']:.4f}")