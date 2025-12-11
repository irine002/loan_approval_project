import streamlit as st
import pandas as pd
import pickle
from src.preprocess import load_and_preprocess

# Load model
with open("loan_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🏦 Loan Approval Prediction App")

st.write("""
This app predicts whether a **loan application will be approved**  
based on applicant information.
""")

# Sidebar input fields
st.sidebar.header("Enter Applicant Details")

Gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
Married = st.sidebar.selectbox("Married", ["Yes", "No"])
Dependents = st.sidebar.selectbox("Dependents", ["0", "1", "2", "3+"])
Education = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
Self_Employed = st.sidebar.selectbox("Self Employed", ["Yes", "No"])
ApplicantIncome = st.sidebar.number_input("Applicant Income", min_value=0)
CoapplicantIncome = st.sidebar.number_input("Coapplicant Income", min_value=0)
LoanAmount = st.sidebar.number_input("Loan Amount", min_value=0)
Loan_Amount_Term = st.sidebar.selectbox("Loan Term (Months)", [360, 180, 120, 84])
Credit_History = st.sidebar.selectbox("Credit History", [1.0, 0.0])
Property_Area = st.sidebar.selectbox("Property Area", ["Urban", "Rural", "Semiurban"])

# Convert inputs to numeric values (same as preprocessing)
input_data = pd.DataFrame({
    "Gender": [1 if Gender == "Male" else 0],
    "Married": [1 if Married == "Yes" else 0],
    "Dependents": [0 if Dependents == "0" else 1 if Dependents == "1" else 2 if Dependents == "2" else 3],
    "Education": [0 if Education == "Graduate" else 1],
    "Self_Employed": [1 if Self_Employed == "Yes" else 0],
    "ApplicantIncome": [ApplicantIncome],
    "CoapplicantIncome": [CoapplicantIncome],
    "LoanAmount": [LoanAmount],
    "Loan_Amount_Term": [Loan_Amount_Term],
    "Credit_History": [Credit_History],
    "Property_Area": [2 if Property_Area == "Urban" else 0 if Property_Area == "Rural" else 1]
})

if st.sidebar.button("Predict Loan Approval"):
    prediction = model.predict(input_data)[0]
    result = "Approved ✅" if prediction == 1 else "Rejected ❌"
    
    st.subheader("Prediction Result")
    st.write(f"Loan Status: **{result}**")
