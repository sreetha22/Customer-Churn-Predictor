import streamlit as st
import pandas as pd
import joblib

# Set Page Style
st.set_page_config(page_title="ChurnAI Analytics", page_icon="📈")

# Load model
model = joblib.load("churn_model.pkl")

st.title("🛡️ Customer Risk Analysis")
st.markdown("---")

# Layout: Inputs on the left, Chart on the right
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("User Inputs")
    tenure = st.slider("Tenure (Months)", 1, 72, 12)
    monthly = st.number_input("Monthly Charges ($)", 10, 150, 50)
    contract = st.selectbox("Contract Type", [0, 1, 2], 
                            format_func=lambda x: ["Month-to-Month", "One Year", "Two Year"][x])

# Logic
features = pd.DataFrame([[tenure, monthly, contract]], 
                        columns=['tenure', 'MonthlyCharges', 'Contract'])
prediction = model.predict(features)
prob = model.predict_proba(features)[0]

with col2:
    st.subheader("AI Decision Logic")
    # Importance Chart: Shows which factors the model cares about most
    importance = pd.DataFrame({
        'Factor': ['Tenure', 'Charges', 'Contract'],
        'Weight': model.feature_importances_
    }).set_index('Factor')
    
    st.bar_chart(importance)

st.markdown("---")

# Result Display
if prediction[0] == 1:
    st.error(f"🚨 **High Risk Alert** ({prob[1]*100:.1f}% Churn Probability)")
    st.write("Recommendation: Offer a discount or a longer-term contract.")
else:
    st.success(f"✅ **Low Risk** ({prob[0]*100:.1f}% Loyalty Probability)")
    st.write("Recommendation: Good candidate for upselling new features.")