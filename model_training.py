"""
model_training.py
Trains and evaluates ML models for price prediction,
deal classification, and outlier detection.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

MODEL_DIR = os.path.dirname(__file__)

# ─────────────────────────────────────────────
# 1. Price Prediction
# ─────────────────────────────────────────────

def train_random_forest(X_train, y_train, n_estimators: int = 200, random_state: int = 42):
    """Train a Random Forest Regressor (primary model)."""
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_split=4,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def train_linear_regression(X_train, y_train):
    """Train Linear Regression (comparison model)."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_decision_tree(X_train, y_train, random_state: int = 42):
    """Train Decision Tree Regressor (comparison model)."""
    model = DecisionTreeRegressor(max_depth=8, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, name: str = "Model") -> dict:
    """Return MAE, MSE, RMSE, R² for a fitted model."""
    y_pred = model.predict(X_test)
    mae   = mean_absolute_error(y_test, y_pred)
    mse   = mean_squared_error(y_test, y_pred)
    rmse  = np.sqrt(mse)
    r2    = r2_score(y_test, y_pred)
    return {"name": name, "MAE": round(mae, 4), "MSE": round(mse, 4),
            "RMSE": round(rmse, 4), "R2": round(r2, 4)}


# ─────────────────────────────────────────────
# 2. Deal Classification
# ─────────────────────────────────────────────

def classify_deal(actual_price: float, predicted_price: float,
                  threshold: float = 0.10) -> dict:
    """
    Rule-based deal classifier.
    threshold = 0.10 → ±10 % band around predicted price.

    Returns dict with: label, color, emoji, difference, pct_diff
    """
    diff     = actual_price - predicted_price
    pct_diff = diff / predicted_price  # positive → overpriced, negative → bargain

    if pct_diff < -threshold:
        label = "Best Deal 🟢"
        status = "best"
        color  = "#16A34A"
        emoji  = "🟢"
    elif pct_diff > threshold:
        label = "Overpriced 🔴"
        status = "overpriced"
        color  = "#DC2626"
        emoji  = "🔴"
    else:
        label = "Fair Price 🟡"
        status = "fair"
        color  = "#F59E0B"
        emoji  = "🟡"

    return {
        "label":      label,
        "status":     status,
        "color":      color,
        "emoji":      emoji,
        "difference": round(diff, 2),
        "pct_diff":   round(pct_diff * 100, 2)
    }


# ─────────────────────────────────────────────
# 3. Outlier Detection – Isolation Forest
# ─────────────────────────────────────────────

def train_isolation_forest(X, contamination: float = 0.05, random_state: int = 42):
    """Fit an Isolation Forest on the full feature set."""
    iso = IsolationForest(contamination=contamination, random_state=random_state, n_jobs=-1)
    iso.fit(X)
    return iso


def is_anomaly(iso_model, X_input: pd.DataFrame) -> bool:
    """
    Return True if the input is flagged as an anomaly (-1 from Isolation Forest).
    Also returns the anomaly score (lower = more anomalous).
    """
    prediction = iso_model.predict(X_input)   # 1 = normal, -1 = anomaly
    score      = iso_model.decision_function(X_input)[0]  # negative = more anomalous
    return prediction[0] == -1, round(float(score), 4)


# ─────────────────────────────────────────────
# 4. Feature Importance
# ─────────────────────────────────────────────

FEATURE_NAMES = [
    "Year", "Present Price (Lakhs)", "KM Driven", "Car Age",
    "Fuel Type", "Seller Type", "Transmission", "Owner"
]

def get_feature_importance(rf_model) -> pd.DataFrame:
    """Extract and sort feature importances from the Random Forest."""
    importances = rf_model.feature_importances_
    df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "Importance": importances
    }).sort_values("Importance", ascending=False)
    return df


# ─────────────────────────────────────────────
# 5. Persistence helpers
# ─────────────────────────────────────────────

def save_model(obj, filename: str):
    path = os.path.join(MODEL_DIR, filename)
    joblib.dump(obj, path)
    return path


def load_model(filename: str):
    path = os.path.join(MODEL_DIR, filename)
    return joblib.load(path)
