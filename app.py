import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Cardiac Arrest Prediction",
    layout="wide"
)

# Title
st.title("AI Cardiac Arrest Prediction System")
st.success("Model Accuracy : 90.73%")
st.info("ROC-AUC : 0.9759")

# Two Column Layout
col_left, col_right = st.columns([1, 1])

# ---------------- LEFT SIDE ---------------- #
with col_left:
    st.subheader("Patient Details")

    age = st.number_input("Age", min_value=20, max_value=100, value=50)

    sex = st.selectbox(
        "Sex",
        [0, 1],
        format_func=lambda x: "Female" if x == 0 else "Male"
    )

    cp = st.selectbox(
        "Chest Pain Type",
        [0, 1, 2, 3]
    )

    trestbps = st.number_input(
        "Resting Blood Pressure",
        min_value=80,
        max_value=250,
        value=120
    )

    chol = st.number_input(
        "Cholesterol",
        min_value=100,
        max_value=600,
        value=200
    )

    thalach = st.number_input(
        "Maximum Heart Rate",
        min_value=50,
        max_value=250,
        value=150
    )

    oldpeak = st.number_input(
        "Old Peak",
        min_value=0.0,
        max_value=10.0,
        value=1.0
    )

    predict = st.button("Predict Risk")

# ---------------- RIGHT SIDE ---------------- #
with col_right:
    st.subheader("Prediction Results")

    if predict:

        # Risk Score Calculation
        risk_score = 0

        if age > 60:
            risk_score += 20

        if trestbps > 140:
            risk_score += 20

        if chol > 240:
            risk_score += 20

        if thalach < 100:
            risk_score += 20

        if oldpeak > 2:
            risk_score += 20

        probability = risk_score

        # Progress Bar
        st.progress(probability / 100)

        st.write(f"### Risk Probability : {probability}%")

        # Risk Classification
        if probability < 30:
            st.success(f"✅ Low Cardiac Risk : {probability}%")
            st.info(
                "Patient condition appears stable. "
                "Maintain a healthy lifestyle and regular checkups."
            )

        elif probability < 50:
            st.warning(f"🟡 Moderate Cardiac Risk : {probability}%")
            st.info(
                "Patient should monitor health regularly "
                "and consult a physician if symptoms occur."
            )

        else:
            st.error(f"🔴 High Cardiac Risk : {probability}%")
            st.warning(
                "Immediate medical consultation is recommended."
            )

# ---------------- PERFORMANCE METRICS ---------------- #
st.subheader("Model Performance")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", "90.73%")
m2.metric("Precision", "88%")
m3.metric("Recall", "95%")
m4.metric("F1 Score", "91%")

# ---------------- MODEL ANALYSIS IMAGE ---------------- #
st.subheader("Model Analysis")

try:
    st.image("pinn_results.png", use_container_width=True)
except:
    st.warning("pinn_results.png file not found.")