import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

# ===============================
# PATHS (CHANGE ONLY IF NEEDED)
# ===============================

train_file = r"C:\Users\Jagruthi\Downloads\CloudD1\train_FD001.txt"
test_file = r"C:\Users\Jagruthi\Downloads\CloudD1\test_FD001.txt"
rul_file = r"C:\Users\Jagruthi\Downloads\CloudD1\RUL_FD001.txt"

# ===============================
# LOAD TRAINING DATA
# ===============================

columns = ["unit", "cycle"] + \
          [f"op_setting_{i}" for i in range(1,4)] + \
          [f"sensor_{i}" for i in range(1,22)]

train_df = pd.read_csv(train_file, sep=" ", header=None)
train_df = train_df.iloc[:, :26]
train_df.columns = columns

# Create RUL
rul = train_df.groupby("unit")["cycle"].max().reset_index()
rul.columns = ["unit", "max_cycle"]

train_df = train_df.merge(rul, on="unit")
train_df["RUL"] = train_df["max_cycle"] - train_df["cycle"]
train_df.drop(["max_cycle"], axis=1, inplace=True)

print("Training data loaded successfully.")

# ===============================
# TRAIN MODEL
# ===============================

X = train_df.drop(["unit", "cycle", "RUL"], axis=1)
y = train_df["RUL"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model training completed.")

# Save model
joblib.dump(model, "rul_model.pkl")
print("Model saved as rul_model.pkl")

# ===============================
# TEST ON TEST DATA
# ===============================

test_df = pd.read_csv(test_file, sep=" ", header=None)
test_df = test_df.iloc[:, :26]
test_df.columns = columns

# Take last cycle of each engine
test_last_cycle = test_df.groupby("unit").last().reset_index()

X_test_final = test_last_cycle.drop(["unit", "cycle"], axis=1)

predictions = model.predict(X_test_final)

# Load true RUL
true_rul = pd.read_csv(rul_file, header=None)
true_rul = true_rul.iloc[:, 0]

rmse = np.sqrt(mean_squared_error(true_rul, predictions))

print("RMSE on Test Data:", rmse)