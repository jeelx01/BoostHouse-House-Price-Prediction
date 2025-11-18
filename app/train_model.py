import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib
import os

DATA_PATH = "data/House Price Prediction Dataset.csv"
MODEL_PATH = "models/house_price_xgb.pkl"

def main():
    df = pd.read_csv(DATA_PATH)

    # Step 1: choose numeric features
    feature_cols = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]
    target_col = "Price"

    X = df[feature_cols]
    y = df[target_col]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Step 2: Train XGBoost
    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5
    )
    model.fit(X_train, y_train)

    # Step 3: Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"model": model, "features": feature_cols},
        MODEL_PATH
    )

    print("Model saved successfully at:", MODEL_PATH)

if __name__ == "__main__":
    main()
