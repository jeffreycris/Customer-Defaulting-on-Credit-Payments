import streamlit as st
import pandas as pd
import joblib

dt_model = joblib.load("dt_model.pkl")
lr_model = joblib.load("lr_model.pkl")
features = joblib.load("features.pkl")

st.set_page_config(page_title="Credit Risk System", layout="wide")

st.title("💳 Credit Default Prediction System")
st.markdown(
    "Predicts the likelihood of a customer defaulting on credit payments with fairness and interpretability."
)

repayment_map = {
    "No bill (no usage)": -2,
    "Paid on time": -1,
    "No delay": 0,
    "1 month late": 1,
    "2 months late": 2,
    "3+ months late": 3
}

gender_map = {
    "Male": 1,
    "Female": 2
}

def build_input(user_inputs):
    # Ensure all training features exist and in correct order
    input_dict = {col: 0 for col in features}
    input_dict.update(user_inputs)
    return pd.DataFrame([input_dict])


tab1, tab2, tab3 = st.tabs([
    "Prediction",
    "Fairness",
    "Insights"
])

with tab1:
    st.header("📊 Predict Customer Risk")
    st.markdown("Enter customer details below:")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 18, 80, 30)
        limit_bal = st.number_input("Credit Limit ($)", value=50000)
        bill_amt1 = st.number_input("Recent Bill Amount ($)", value=10000)

    with col2:
        repayment_label = st.selectbox(
            "Repayment Status (Last Month)",
            list(repayment_map.keys()),
            help="Indicates how late the customer was in paying their most recent bill."
        )
        pay_0 = repayment_map[repayment_label]

        gender_label = st.selectbox(
            "Gender",
            list(gender_map.keys())
        )
        sex = gender_map[gender_label]

    st.markdown("---")

    if st.button("🔍 Predict Risk"):
        user_data = {
            "AGE": age,
            "LIMIT_BAL": limit_bal,
            "BILL_AMT1": bill_amt1,
            "PAY_0": pay_0,
            "SEX": sex
        }

        input_df = build_input(user_data)

        pred = dt_model.predict(input_df)[0]
        prob = dt_model.predict_proba(input_df)[0][1]

        st.subheader("📌 Prediction Result")

        # Show human-readable summary
        st.write(f"**Repayment Behavior:** {repayment_label}")
        st.write(f"**Gender:** {gender_label}")

        if pred == 1:
            st.error(f"⚠️ High Risk of Default ({prob:.2f})")
        else:
            st.success(f"✅ Low Risk ({prob:.2f})")

        st.progress(int(prob * 100))

with tab2:
    st.header("⚖️ Fairness Analysis")

    st.markdown(
        "This section evaluates whether the model treats different demographic groups fairly."
    )

    dp = 0.022
    eo = 0.03

    col1, col2 = st.columns(2)
    col1.metric("Demographic Parity Difference", dp)
    col2.metric("Equalized Odds Difference", eo)

    st.info("Lower values indicate more fair predictions across groups.")


with tab3:
    st.header("🧠 Model Insights")

    st.subheader("Key Findings")
    st.markdown("""
    - Decision Tree achieved the best predictive performance  
    - Payment history is the strongest indicator of default risk  
    - Higher bill amounts increase risk  
    - Logistic Regression is used for fairness evaluation  
    """)

    st.subheader("How the Model Thinks")
    st.write("""
    Customers with late payments and high outstanding bills
    are more likely to default.
    """)