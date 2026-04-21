import streamlit as st
import pandas as pd
import pickle
import requests
from streamlit_lottie import st_lottie

# Page Configuration
st.set_page_config(page_title="Purchase Predictor", page_icon="🛍️", layout="centered")

# Custom CSS for a better UI
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stNumberInput, .stSelectbox {
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# Function to load Lottie Animations
def load_lottieurl(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

lottie_hello = load_lottieurl("https://assets5.lottiefiles.com/packages/lf20_V9t630.json")

# Load the Model
@st.cache_resource
def load_model():
    with open('model (5).pkl', 'rb') as file:
        model = pickle.load(file)
    return model

model = load_model()

# Header Section
with st.container():
    st.title("Predictive Analytics Dashboard")
    st_lottie(lottie_hello, height=200, key="coding")
    st.write("Determine if a customer is likely to make a purchase based on their profile.")

st.markdown("---")

# Input Section
st.subheader("Customer Characteristics")
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ("Male", "Female"))
    age = st.number_input("Age", min_value=1, max_value=100, value=25)

with col2:
    salary = st.number_input("Estimated Annual Salary ($)", min_value=1000, value=50000, step=500)

# Feature Transformation
# Note: Ensure your training encoding matches here. 
# Assuming 1 for Male, 0 for Female based on typical preprocessing.
gender_encoded = 1 if gender == "Male" else 0

# Create DataFrame for prediction
input_data = pd.DataFrame([[gender_encoded, age, salary]], 
                         columns=['Gender', 'Age', 'EstimatedSalary'])

# Prediction
if st.button("Analyze Behavior"):
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    st.markdown("---")
    if prediction[0] == 1:
        st.success("### Result: High Probability of Purchase! 🛒")
        st.balloons()
    else:
        st.warning("### Result: Unlikely to Purchase at this time.")
    
    st.write(f"**Confidence Level:** {max(prediction_proba[0])*100:.2f}%")
