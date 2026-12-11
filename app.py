import streamlit as st
import pandas as pd
import joblib

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = joblib.load("churn_model.pkl")


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)


# ==========================================
# HEADER
# ==========================================

st.title("📊 Customer Churn Prediction")

st.write(
    "A Machine Learning application that predicts "
    "whether a customer is likely to churn."
)

st.caption(
    "Model used: Logistic Regression | "
    "Accuracy: 80.55%"
)

st.divider()


# ==========================================
# CUSTOMER INFORMATION
# ==========================================

st.header("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12
    )

with col2:

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )


# ==========================================
# SERVICES
# ==========================================

st.header("🛠️ Services")

col1, col2 = st.columns(2)

with col1:

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

with col2:

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )


# ==========================================
# ACCOUNT INFORMATION
# ==========================================

st.header("💳 Account Information")

col1, col2 = st.columns(2)

with col1:

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with col2:

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


# ==========================================
# CHARGES
# ==========================================

st.header("💰 Charges")

col1, col2 = st.columns(2)

with col1:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

with col2:

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=float(monthly_charges * tenure)
    )


# ==========================================
# PREDICTION BUTTON
# ==========================================

st.divider()

predict_button = st.button(
    "🔮 Predict Customer Churn",
    use_container_width=True
)


# ==========================================
# PREDICTION
# ==========================================

if predict_button:

    input_data = pd.DataFrame({

        "gender": [gender],

        "SeniorCitizen": [senior_citizen],

        "Partner": [partner],

        "Dependents": [dependents],

        "tenure": [tenure],

        "PhoneService": [phone_service],

        "MultipleLines": [multiple_lines],

        "InternetService": [internet_service],

        "OnlineSecurity": [online_security],

        "OnlineBackup": [online_backup],

        "DeviceProtection": [device_protection],

        "TechSupport": [tech_support],

        "StreamingTV": [streaming_tv],

        "StreamingMovies": [streaming_movies],

        "Contract": [contract],

        "PaperlessBilling": [paperless_billing],

        "PaymentMethod": [payment_method],

        "MonthlyCharges": [monthly_charges],

        "TotalCharges": [total_charges]
    })


    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1]


    # ======================================
    # RESULT
    # ======================================

    st.divider()

    st.header("📌 Prediction Result")


    if prediction == 1:

        st.error(
            "⚠️ Customer is likely to churn."
        )

        st.write(
            f"**Churn Probability: "
            f"{probability * 100:.2f}%**"
        )

        st.info(
            "The model predicts that this customer "
            "has a higher likelihood of leaving the service."
        )

    else:

        st.success(
            "✅ Customer is unlikely to churn."
        )

        st.write(
            f"**Churn Probability: "
            f"{probability * 100:.2f}%**"
        )

        st.info(
            "The model predicts that this customer "
            "is more likely to continue using the service."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer Churn Prediction | "
    "Machine Learning Project"
)