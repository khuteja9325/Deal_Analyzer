"""
generate_dataset.py
Generates a synthetic CarDekho-style dataset for the Smart Car Price & Deal Analyzer.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 500

car_names = [
    "Maruti Swift", "Maruti Wagon R", "Maruti Alto", "Maruti Baleno", "Maruti Dzire",
    "Hyundai i20", "Hyundai Creta", "Hyundai Verna", "Hyundai Grand i10", "Hyundai Venue",
    "Honda City", "Honda Amaze", "Honda Jazz", "Honda WR-V", "Honda BR-V",
    "Toyota Innova", "Toyota Fortuner", "Toyota Corolla", "Toyota Etios", "Toyota Glanza",
    "Mahindra XUV500", "Mahindra Scorpio", "Mahindra Bolero", "Mahindra Thar", "Mahindra KUV100",
    "Tata Nexon", "Tata Harrier", "Tata Tiago", "Tata Tigor", "Tata Altroz",
    "Ford EcoSport", "Ford Figo", "Ford Freestyle", "Renault Kwid", "Renault Duster",
    "Volkswagen Polo", "Volkswagen Vento", "Skoda Rapid", "Skoda Octavia", "Kia Seltos"
]

years = np.random.randint(2010, 2023, n)
fuel_types = np.random.choice(["Petrol", "Diesel", "CNG"], n, p=[0.55, 0.35, 0.10])
seller_types = np.random.choice(["Dealer", "Individual", "Trustmark Dealer"], n, p=[0.45, 0.40, 0.15])
transmissions = np.random.choice(["Manual", "Automatic"], n, p=[0.70, 0.30])
owners = np.random.choice(["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"], n, p=[0.55, 0.30, 0.10, 0.05])

car_age = 2024 - years
km_driven = np.round(car_age * np.random.randint(8000, 18000, n) + np.random.randint(-5000, 5000, n)).clip(500, 250000).astype(int)

# Compute a base present price for each car
car_name_col = np.random.choice(car_names, n)
present_price = np.round(
    np.random.uniform(3.5, 35.0, n) +
    (transmissions == "Automatic") * np.random.uniform(1, 3, n) +
    (fuel_types == "Diesel") * np.random.uniform(0.5, 2, n),
    2
)

# Selling price depends on age, km, and present price with some noise
depreciation = 1 - (0.04 * car_age + 0.00001 * km_driven)
depreciation = depreciation.clip(0.15, 0.95)
selling_price = np.round(
    present_price * depreciation * np.random.uniform(0.85, 1.10, n),
    2
).clip(0.5, None)

data = pd.DataFrame({
    "name": car_name_col,
    "year": years,
    "selling_price": selling_price,
    "present_price": present_price,
    "km_driven": km_driven,
    "fuel": fuel_types,
    "seller_type": seller_types,
    "transmission": transmissions,
    "owner": owners
})

data.to_csv(os.path.join(os.path.dirname(__file__), "dataset.csv"), index=False)
print(f"Dataset generated: {len(data)} rows")
print(data.head())
