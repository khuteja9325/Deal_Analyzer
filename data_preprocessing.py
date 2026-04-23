"""
data_preprocessing.py
Handles all data loading, cleaning, feature engineering, and encoding
for the Smart Car Price & Deal Analyzer.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os

CURRENT_YEAR = 2024

# Columns to label-encode
CATEGORICAL_COLS = ["fuel", "seller_type", "transmission", "owner"]


def load_data(path: str = "dataset.csv") -> pd.DataFrame:
    """Load raw CSV dataset."""
    df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame):
    """
    Full preprocessing pipeline:
      1. Drop duplicates
      2. Handle missing values
      3. Feature engineering (Car Age)
      4. Label encode categoricals
      5. Return processed df + encoders
    """
    df = df.copy()

    # 1. Drop duplicates
    df.drop_duplicates(inplace=True)

    # 2. Missing values – fill numerics with median, categoricals with mode
    for col in df.select_dtypes(include=np.number).columns:
        df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include="object").columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

    # 3. Feature engineering
    df["car_age"] = CURRENT_YEAR - df["year"]

    # 4. Label encode categorical variables; store encoders for inverse transform
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders


def get_feature_target(df: pd.DataFrame):
    """Return feature matrix X and target y for price prediction."""
    feature_cols = [
        "year", "present_price", "km_driven", "car_age",
        "fuel_enc", "seller_type_enc", "transmission_enc", "owner_enc"
    ]
    X = df[feature_cols]
    y = df["selling_price"]
    return X, y


def split_data(X, y, test_size: float = 0.20, random_state: int = 42):
    """80/20 train-test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def encode_input(user_input: dict, encoders: dict) -> pd.DataFrame:
    """
    Encode a single user-supplied car dictionary into the feature vector
    the model expects.

    user_input keys: year, present_price, km_driven,
                     fuel, seller_type, transmission, owner
    """
    row = user_input.copy()
    row["car_age"] = CURRENT_YEAR - row["year"]

    for col in CATEGORICAL_COLS:
        le = encoders[col]
        val = str(row[col])
        if val in le.classes_:
            row[col + "_enc"] = int(le.transform([val])[0])
        else:
            # unseen label – use 0 as fallback
            row[col + "_enc"] = 0

    feature_cols = [
        "year", "present_price", "km_driven", "car_age",
        "fuel_enc", "seller_type_enc", "transmission_enc", "owner_enc"
    ]
    return pd.DataFrame([{c: row[c] for c in feature_cols}])
