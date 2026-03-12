import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# Try to import TensorFlow
try:
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    TENSORFLOW_AVAILABLE = False

# Set page configuration
st.set_page_config(page_title="Student Grade Prediction", layout="centered")

# Title
st.title("Student Grade Prediction System")

# Load models and scaler
@st.cache_resource
def load_models_and_scaler():
    """Load all trained models and scaler."""
    scaler = joblib.load('models/scaler.pkl')
    slr = joblib.load('models/slr.pkl')
    mlr = joblib.load('models/mlr.pkl')
    pr = joblib.load('models/pr.pkl')
    knn = joblib.load('models/knn.pkl')
    poly_transform = joblib.load('models/poly_transform.pkl')
    
    # Load ANN - try TensorFlow first, then fallback to joblib
    ann = None
    if TENSORFLOW_AVAILABLE:
        try:
            ann = load_model('models/ann.h5')
        except:
            ann = joblib.load('models/ann.h5')
    else:
        ann = joblib.load('models/ann.h5')
    
    return scaler, slr, mlr, pr, knn, poly_transform, ann

# Load all models
try:
    scaler, slr, mlr, pr, knn, poly_transform, ann = load_models_and_scaler()
    st.success("✓ All models loaded successfully!")
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# Create input form
st.header("Enter Student Information")

col1, col2 = st.columns(2)

with col1:
    studytime = st.number_input("Study Time (hours per week)", min_value=0.0, max_value=10.0, value=2.0)
    failures = st.number_input("Number of Past Class Failures", min_value=0, max_value=4, value=0)
    absences = st.number_input("Number of School Absences", min_value=0, max_value=93, value=0)

with col2:
    g1 = st.number_input("G1 (First Period Grade)", min_value=0, max_value=20, value=10)
    g2 = st.number_input("G2 (Second Period Grade)", min_value=0, max_value=20, value=10)

# Model selection
st.header("Select Model")
model_choice = st.selectbox(
    "Choose a prediction model:",
    ["SLR", "MLR", "Polynomial Regression", "KNN", "ANN"],
    index=1
)

# Prepare input data
input_features = np.array([[studytime, failures, absences, g1, g2]])
input_features_scaled = scaler.transform(input_features)

# Prediction button
if st.button("Predict Grade", use_container_width=True):
    try:
        if model_choice == "SLR":
            # Simple Linear Regression uses only studytime (first feature)
            X_pred = input_features_scaled[:, 0].reshape(-1, 1)
            prediction = slr.predict(X_pred)[0]
            
        elif model_choice == "MLR":
            # Multiple Linear Regression uses all scaled features
            prediction = mlr.predict(input_features_scaled)[0]
            
        elif model_choice == "Polynomial Regression":
            # Polynomial Regression with degree 2
            X_pred_poly = poly_transform.transform(input_features_scaled)
            prediction = pr.predict(X_pred_poly)[0]
            
        elif model_choice == "KNN":
            # KNN Regressor
            prediction = knn.predict(input_features_scaled)[0]
            
        elif model_choice == "ANN":
            # Artificial Neural Network
            if TENSORFLOW_AVAILABLE:
                try:
                    prediction = ann.predict(input_features_scaled, verbose=0)[0][0]
                except:
                    # Fallback if ann is joblib model
                    prediction = ann.predict(input_features_scaled)[0]
            else:
                prediction = ann.predict(input_features_scaled)[0]
        
        # Display prediction
        st.success(f"### Predicted Grade (G3): **{prediction:.2f}**")
        
        # Additional information
        st.info(f"Model used: **{model_choice}**")
        
    except Exception as e:
        st.error(f"Error making prediction: {e}")

# Display feature information
st.header("Feature Information")
st.markdown("""
- **Study Time**: Weekly study hours (0-10)
- **Failures**: Number of past class failures (0-4)
- **Absences**: Number of school absences (0-93)
- **G1**: First period grade (0-20)
- **G2**: Second period grade (0-20)
- **G3**: Final grade (target variable, 0-20)
""")
