import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

def main():
    st.title("🏠 BoostHouse - House Price Predictor")

    Area = st.number_input("Area (sq ft)", min_value=100, value=1500)
    Bedrooms = st.number_input("Bedrooms", min_value=1, value=3)
    Bathrooms = st.number_input("Bathrooms", min_value=1, value=2)
    Floors = st.number_input("Floors", min_value=1, value=1)
    YearBuilt = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000)

    if st.button("Predict Price"):
        payload = {
            "Area": Area,
            "Bedrooms": Bedrooms,
            "Bathrooms": Bathrooms,
            "Floors": Floors,
            "YearBuilt": YearBuilt
        }

        try:
            response = requests.post(API_URL, json=payload)
            if response.status_code == 200:
                price = response.json()["predicted_price"]
                st.success(f"Estimated Price: ₹ {price:,.2f}")
            else:
                st.error(f"API Error: {response.text}")
        except Exception as e:
            st.error(f"Connection Error: {e}")

if __name__ == "__main__":
    main()
