import pandas as pd
import joblib
import os
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

MODEL_PATH = "models/house_price_xgb.pkl"
DATA_PATH = "data/House Price Prediction Dataset.csv"

class HousePriceModel:
    def __init__(self, model=None, feature_cols=None):
        self.model = model
        self.feature_cols = feature_cols

    # -----------------------------
    # TRAIN MODEL
    # -----------------------------
    def train(self, csv_path=DATA_PATH):
        df = pd.read_csv(csv_path)

        # Using your numeric feature columns
        self.feature_cols = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]
        target_col = "Price"

        X = df[self.feature_cols]
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5
        )
        self.model.fit(X_train, y_train)

        # Save immediately
        self.save(MODEL_PATH)
        print("Model trained & saved at:", MODEL_PATH)

    # -----------------------------
    # PREDICT PRICE
    # -----------------------------
    def predict(self, features: dict):
        """
        Example input:
        {
            "Area": 1500,
            "Bedrooms": 3,
            "Bathrooms": 2,
            "Floors": 1,
            "YearBuilt": 2000
        }
        """

        # Load model if not loaded
        if self.model is None or self.feature_cols is None:
            self.load(MODEL_PATH)

        # Convert features to a DataFrame row
        df = pd.DataFrame([features], columns=self.feature_cols)

        prediction = self.model.predict(df)[0]
        return float(prediction)

    # -----------------------------
    # SAVE MODEL
    # -----------------------------
    def save(self, path=MODEL_PATH):
        os.makedirs("models", exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "features": self.feature_cols
            },
            path
        )

    # -----------------------------
    # LOAD MODEL
    # -----------------------------
    def load(self, path=MODEL_PATH):
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_cols = data["features"]
        return self
