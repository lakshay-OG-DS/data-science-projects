import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

# Load the trained model and the exact feature order used during training.
bundle = joblib.load("telco_churn_model.joblib")
model = bundle["model"]
feature_columns = bundle["feature_columns"]

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #ffffff;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #60a5fa;
}
.subtitle {
    color: #9ca3af;
    font-size: 17px;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 25px;
    font-weight: bold;
}
div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">⚡ ChurnIQ</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Customer Churn Prediction & Intelligence Dashboard</div>',
    unsafe_allow_html=True
)
st.divider()

st.sidebar.title("📌 About ChurnIQ")
st.sidebar.write("""
ChurnIQ uses a machine learning model to estimate whether a
telecommunications customer may leave the company.

**Model:** XGBoost Classifier  
**Task:** Binary Classification
""")
st.sidebar.info(
    "Educational ML project. Predictions are estimates, not guarantees."
)

st.subheader("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=500.0,
        value=70.0
    )

with col2:
    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )
    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

st.divider()

if st.button("🚀 Predict Customer Churn", use_container_width=True):
    input_data = pd.DataFrame([{
        "Gender": gender,
        "Tenure Months": tenure,
        "Online Security": online_security,
        "Tech Support": tech_support,
        "Monthly Charges": monthly_charges
    }])

    # Match the one-hot encoding and column order used during training.
    input_data = pd.get_dummies(
        input_data,
        columns=["Gender", "Online Security", "Tech Support"]
    )
    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    # Find the probability belonging to class 1 (Churn).
    churn_classes = model.classes_
    churn_index = list(churn_classes).index(1)
    churn_probability = float(probabilities[churn_index])

    st.divider()
    st.subheader("📊 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == 1:
            st.error("⚠️ Predicted: Customer Churn")
        else:
            st.success("✅ Predicted: Customer Retention")

    with result_col2:
        st.metric(
            "Estimated Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    st.progress(churn_probability)
    st.caption(
        "This is the model's estimated probability, not a guarantee "
        "of future customer behaviour."
    )

    if prediction == 1:
        st.warning(
            "The model flags this customer as potentially at risk. "
            "A business should investigate the customer's experience "
            "before taking action."
        )
    else:
        st.info("The model predicts that this customer is more likely to stay.")

st.divider()
st.caption("ChurnIQ | Built with Python, XGBoost, Pandas & Streamlit")
