from tensorflow.keras.models import load_model
import pickle
import pandas as pd
import numpy as np
import streamlit as st

## Load the trained model, scaler, and label encoder
model = load_model('model.h5')
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)
with open('one_hot_encoder.pkl', 'rb') as f:
    one_hot_encoder = pickle.load(f)
    
st.title("Customer Churn Prediction")

# User input
geography = st.selectbox('Geography', one_hot_encoder.categories_[0])
gender = st.selectbox('Gender', label_encoder.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

# Prepare the input data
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

geography_encoded = one_hot_encoder.transform([[geography]]).toarray()
input_data = pd.concat([input_data, pd.DataFrame(geography_encoded, columns=one_hot_encoder.get_feature_names_out())], axis=1)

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

# Scale input
input_data_scaled = scaler.transform(input_data)

if st.button('Predict'):
    prediction = model.predict(input_data_scaled)
    churn_probability = prediction[0][0]
    st.write(f'Churn Probability: {churn_probability:.2f}')
    if churn_probability > 0.5:
        st.write('The customer is likely to churn.')
    else:
        st.write('The customer is unlikely to churn.')