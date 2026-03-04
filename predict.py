import pandas as pd
import joblib
import numpy as np

# Load trained model
model = joblib.load("rul_model.pkl")

# Define columns (same as training)
columns = ["unit", "cycle"] + \
          [f"op_setting_{i}" for i in range(1,4)] + \
          [f"sensor_{i}" for i in range(1,22)]

# Example: simulate one engine last-cycle data
# (In Azure this will come from uploaded CSV)

sample_input = {
    "op_setting_1": 0.0,
    "op_setting_2": 0.0,
    "op_setting_3": 100.0,
}

# Add 21 sensor values randomly (for testing)
for i in range(1, 22):
    sample_input[f"sensor_{i}"] = np.random.uniform(0, 100)

# Convert to DataFrame
input_df = pd.DataFrame([sample_input])

# Predict RUL
prediction = model.predict(input_df)

print("Predicted Remaining Useful Life:", prediction[0])