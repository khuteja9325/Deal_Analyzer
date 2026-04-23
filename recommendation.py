"""
recommendation.py
K-Nearest Neighbours recommendation engine for similar car listings.
"""

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class CarRecommender:
    """
    Fits a KNN model on the processed dataset and returns
    the top-k most similar cars for a given input.
    """

    def __init__(self, n_neighbors: int = 6):
        self.n_neighbors = n_neighbors          # +1 because query itself may appear
        self.knn   = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean", n_jobs=-1)
        self.scaler = StandardScaler()
        self.df_raw = None                       # original rows for display

    # Features used for similarity (numeric only)
    FEATURES = [
        "year", "present_price", "km_driven", "car_age",
        "fuel_enc", "seller_type_enc", "transmission_enc", "owner_enc"
    ]

    def fit(self, df_processed: pd.DataFrame, df_raw: pd.DataFrame):
        """Fit scaler + KNN on the processed feature matrix."""
        self.df_raw    = df_raw.reset_index(drop=True)
        self.df_proc   = df_processed.reset_index(drop=True)

        X = df_processed[self.FEATURES].values
        X_scaled = self.scaler.fit_transform(X)
        self.knn.fit(X_scaled)
        self._X_scaled = X_scaled

    def recommend(self, X_input: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
        """
        Return top_k similar cars.
        X_input: single-row DataFrame with the same FEATURES.
        """
        x = self.scaler.transform(X_input[self.FEATURES].values)
        distances, indices = self.knn.kneighbors(x)

        # Flatten and skip index 0 if it's a near-perfect match (distance ≈ 0)
        flat_idx  = indices[0]
        flat_dist = distances[0]

        recs = []
        for idx, dist in zip(flat_idx, flat_dist):
            if dist < 1e-6:     # skip exact self-match
                continue
            row = self.df_raw.iloc[idx].copy()
            row["similarity_score"] = round(1 / (1 + dist), 4)
            recs.append(row)
            if len(recs) >= top_k:
                break

        if not recs:
            return pd.DataFrame()

        result = pd.DataFrame(recs)[[
            "name", "year", "selling_price", "km_driven",
            "fuel", "transmission", "similarity_score"
        ]].reset_index(drop=True)
        return result
