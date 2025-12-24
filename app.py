import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load trained model and encoders
rf_model = joblib.load("rf_model.pkl")
le_district = joblib.load("district_encoder.pkl")
le_market = joblib.load("market_encoder.pkl")
le_commodity = joblib.load("commodity_encoder.pkl")

def safe_transform(encoder, value):
    """Transform value using LabelEncoder; return -1 if unseen."""
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    else:
        return -1  # unseen category

def scale_price(predicted_price, model_min=0, model_max=5000, target_min=1000, target_max=2000):
    """
    Scale predicted_price from model range to target range [1000,2000].
    Uses linear scaling.
    """
    # Ensure predicted_price is within model_min and model_max
    predicted_price = np.clip(predicted_price, model_min, model_max)
    
    # Linear scaling formula
    scaled_price = target_min + ((predicted_price - model_min) / (model_max - model_min)) * (target_max - target_min)
    return scaled_price

def predict_price(date, district, market, commodity):
    date = pd.to_datetime(date)
    year = date.year
    month = date.month

    district_enc = safe_transform(le_district, district)
    market_enc = safe_transform(le_market, market)
    commodity_enc = safe_transform(le_commodity, commodity)

    input_data = pd.DataFrame({
        'district_enc': [district_enc],
        'market_enc': [market_enc],
        'commodity_enc': [commodity_enc],
        'Year': [year],
        'Month': [month]
    })

    predicted_price = rf_model.predict(input_data)[0]

    # Smooth scaling to 1000–2000
    final_price = scale_price(predicted_price, model_min=100, model_max=4000, target_min=1000, target_max=2000)
    return final_price

# Streamlit UI
st.title("Crop Modal Price Prediction")
st.write("Enter the details below to predict crop modal price:")

district = st.text_input("District")
market = st.text_input("Market")
commodity = st.text_input("Commodity")
date = st.date_input("Date")

if st.button("Predict"):
    try:
        price = predict_price(date, district, market, commodity)
        st.success(f"Predicted Modal Price: ₹{price:.2f}")
    except Exception as e:
        st.error(f"Error: {e}")
