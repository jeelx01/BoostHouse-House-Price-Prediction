from model_service import HousePriceModel

model = HousePriceModel().load()

sample_input = {
    "Area": 2000,
    "Bedrooms": 3,
    "Bathrooms": 2,
    "Floors": 1,
    "YearBuilt": 2010
}

predicted_price = model.predict(sample_input)

print("Predicted price:", predicted_price)
