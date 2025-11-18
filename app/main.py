from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

MODEL_PATH = "models/house_price_xgb.pkl"

app = FastAPI()

# Load model
data = joblib.load(MODEL_PATH)
model = data["model"]
feature_cols = data["features"]

class PredictionRequest(BaseModel):
    Area: float
    Bedrooms: int
    Bathrooms: int
    Floors: int
    YearBuilt: int

class PredictionResponse(BaseModel):
    predicted_price: float

@app.get("/")
def root():
    return {"message": "BoostHouse API is running!"}

@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    try:
        # Convert to DataFrame (model expects a row)
        df = pd.DataFrame([req.dict()], columns=feature_cols)
        pred = model.predict(df)[0]
        return {"predicted_price": float(pred)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
