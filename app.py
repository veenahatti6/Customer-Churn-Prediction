
import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
    }

    .header {
        background: linear-gradient(135deg, #102c46, #205c78);
        padding: 30px;
        border-radius: 15px;
        color: white;
        margin-bottom: 25px;
    }

    .header h1 {
        color: white;
        margin: 0;
    }

    .stButton > button {
        background-color: #102c46;
        color: white;
        border-radius: 10px;
        height: 50px;
        font-size: 18px;
        font-weight: bold;
        width: 100%;
    }

    .stButton > button:hover {
        background-color: #205c78;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# File location
BASE_DIR = Path(__file__).resolve().parent

# Load model and preprocessor
@st.cache_resource
def load_resources():

    model = tf.keras.models.load_model(
        BASE_DIR / 'churn_ann_model.keras'
    )

    with open(BASE_DIR / 'preprocessor.pkl', 'rb') as file:
        preprocessor = pickle.load(file)

    return model, preprocessor

model, preprocessor = load_resources()

# Dashboard header
st.markdown("""
<div class="header">
    <h1>🏦 Customer Churn Prediction</h1>
    <p>AI-Powered Banking Analytics Dashboard</p>
    <p>Deep Learning | Artificial Neural Network</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Predict whether a bank customer is likely to leave "
    "the bank based on their profile and banking activity."
)

st.divider()

# Sidebar
with st.sidebar:

    st.title("📊 About Project")

    st.write(
        "This application uses an Artificial Neural "
        "Network to predict bank customer churn."
    )

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - TensorFlow
    - Keras
    - Scikit-learn
    - Pandas
    - NumPy
    - Streamlit
    - TensorBoard
    """)

    st.divider()

    st.info("Educational Deep Learning Project")

# Customer information
st.subheader("👤 Customer Information")

# Two-column layout
col1, col2 = st.columns(2)

with col1:

    geography = st.selectbox(
        "Geography",
        ["France", "Germany", "Spain"]
    )

    age = st.slider("Age", 18, 92, 40)

    balance = st.number_input(
        "Account Balance",
        min_value=0.0,
        value=60000.0
    )

    tenure = st.slider(
        "Tenure (Years)", 0, 10, 3
    )

    has_cr_card = st.radio(
        "Has Credit Card?",
        ["Yes", "No"],
        horizontal=True
    )

with col2:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    credit_score = st.slider(
        "Credit Score", 300, 850, 650
    )

    estimated_salary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        value=50000.0
    )

    num_of_products = st.slider(
        "Number of Products", 1, 4, 2
    )

    is_active_member = st.radio(
        "Is Active Member?",
        ["Yes", "No"],
        horizontal=True
    )

# Convert Yes/No into numerical values
has_cr_card = 1 if has_cr_card == "Yes" else 0

is_active_member = 1 if is_active_member == "Yes" else 0

# Prepare customer input
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Geography': [geography],
    'Gender': [gender],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

st.divider()

# Prediction button
if st.button(
    "🔍 Predict Customer Churn",
    use_container_width=True
):

    # Preprocess customer data
    input_processed = preprocessor.transform(input_data)

    if hasattr(input_processed, 'toarray'):
        input_processed = input_processed.toarray()

    input_processed = np.asarray(
        input_processed,
        dtype=np.float32
    )

    # Make prediction
    prediction = model.predict(
        input_processed,
        verbose=0
    )

    prediction_proba = float(prediction[0][0])

    # Display results
    st.subheader("📈 Prediction Results")

    result1, result2 = st.columns(2)

    with result1:
        st.metric(
            "Churn Probability",
            f"{prediction_proba:.2%}"
        )

    with result2:
        st.metric(
            "Retention Probability",
            f"{1 - prediction_proba:.2%}"
        )

    st.progress(
        prediction_proba,
        text="Estimated Churn Risk"
    )

    if prediction_proba > 0.5:

        st.error(
            "⚠️ High Churn Risk: "
            "The customer is likely to churn."
        )

        st.warning(
            "Suggested Action: Review customer "
            "engagement and retention strategies."
        )

    else:

        st.success(
            "✅ Low Churn Risk: "
            "The customer is not likely to churn."
        )

        st.info(
            "Suggested Action: Maintain customer "
            "engagement and service quality."
        )

    with st.expander("View Customer Details"):
        st.dataframe(input_data)

# Footer
st.divider()

st.markdown("""
<center>
    <p>Customer Churn Prediction | Deep Learning Project</p>
    <p>Developed using Python, TensorFlow and Streamlit</p>
</center>
""", unsafe_allow_html=True)
