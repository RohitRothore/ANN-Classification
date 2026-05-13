from tensorflow.keras.models import load_model
import pickle
import pandas as pd
import streamlit as st

# Page Config
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# Custom CSS Styling
st.markdown("""
    <style>
        .main {
            background-color: #f5f7fa;
        }

        .stApp {
            background: linear-gradient(to right, #567ecf60, #888aed60);
        }

        .title {
            text-align: center;
            font-size: 40px;
            font-weight: bold;
            color: #1f4e79;
            margin-bottom: 20px;
        }

        .sub-text {
            text-align: center;
            color: gray;
            margin-bottom: 30px;
        }

        .stButton>button {
            width: 100%;
            background-color: #1f77b4;
            color: white;
            border-radius: 10px;
            height: 3em;
            font-size: 18px;
            font-weight: bold;
            border: none;
        }

        .stButton>button:hover {
            background-color: #125d98;
            color: white;
        }

        .prediction-box {
            padding: 20px;
            border-radius: 12px;
            background-color: white;
            box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
            margin-top: 20px;
            text-align: center;
        }
    </style>
""", unsafe_allow_html=True)

# Load model and encoders
model = load_model('model.h5')

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

with open('one_hot_encoder.pkl', 'rb') as f:
    one_hot_encoder = pickle.load(f)

# Title
st.markdown('<div class="title">📊 Customer Churn Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Predict whether a customer is likely to churn or not.</div>', unsafe_allow_html=True)

# Two inputs in one row
col1, col2 = st.columns(2)

with col1:
    geography = st.selectbox('🌍 Geography', one_hot_encoder.categories_[0])

with col2:
    gender = st.selectbox('👤 Gender', label_encoder.classes_)

col3, col4 = st.columns(2)

with col3:
    age = st.slider('🎂 Age', 18, 92)

with col4:
    credit_score = st.number_input('💳 Credit Score', min_value=300, max_value=900)

col5, col6 = st.columns(2)

with col5:
    balance = st.number_input('💰 Balance', min_value=0.0)

with col6:
    estimated_salary = st.number_input('💵 Estimated Salary', min_value=0.0)

col7, col8 = st.columns(2)

with col7:
    tenure = st.slider('📅 Tenure', 0, 10)

with col8:
    num_of_products = st.slider('📦 Number of Products', 1, 4)

col9, col10 = st.columns(2)

with col9:
    has_cr_card = st.selectbox('💳 Has Credit Card', [0, 1])

with col10:
    is_active_member = st.selectbox('✅ Is Active Member', [0, 1])

# Prepare input data
input_data = pd.DataFrame({
    'Gender': [label_encoder.transform([gender])[0]],
    'Age': [age],
    'Balance': [balance],
    'CreditScore': [credit_score],
    'EstimatedSalary': [estimated_salary],
    'Tenure': [tenure],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
})

# One-hot encode geography
geography_encoded = one_hot_encoder.transform([[geography]]).toarray()

input_data = pd.concat([
    input_data,
    pd.DataFrame(
        geography_encoded,
        columns=one_hot_encoder.get_feature_names_out()
    )
], axis=1)

# Correct column order
expected_columns = [
    'CreditScore',
    'Gender',
    'Age',
    'Tenure',
    'Balance',
    'NumOfProducts',
    'HasCrCard',
    'IsActiveMember',
    'EstimatedSalary',
    'Geography_France',
    'Geography_Germany',
    'Geography_Spain'
]

input_data = input_data[expected_columns]

# Scale data
input_data_scaled = scaler.transform(input_data)

# Prediction
if st.button('🚀 Predict Churn'):

    prediction = model.predict(input_data_scaled)
    churn_probability = prediction[0][0]

    st.subheader(f'📈 Churn Probability: {churn_probability:.2f}')

    if churn_probability > 0.5:
        st.error('⚠️ The customer is likely to churn.')
    else:
        st.success('✅ The customer is unlikely to churn.')

    st.markdown('</div>', unsafe_allow_html=True)