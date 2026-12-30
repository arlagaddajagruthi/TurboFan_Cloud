import json
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_squared_error
import joblib

# ===============================
# PATHS (CHANGE ONLY IF NEEDED)
# ===============================

train_file = "train_FD001.txt"
test_file = "test_FD001.txt"
rul_file = "RUL_FD001.txt"  # optional, from the C-MAPSS download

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

# Split by engine so cycles from one engine never land in both sets
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(splitter.split(X, y, groups=train_df["unit"]))
X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model training completed.")
val_rmse = np.sqrt(mean_squared_error(y_val, model.predict(X_val)))
print("Validation RMSE (unseen engines):", val_rmse)

# Save model
joblib.dump(model, "rul_model.pkl")
print("Model saved as rul_model.pkl")

# Typical values, used by the API for inputs a request leaves out
with open("defaults.json", "w") as f:
    json.dump(X_train.median().to_dict(), f)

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

# Load true RUL (skip the test score if the file is absent)
if not os.path.exists(rul_file):
    raise SystemExit("RUL_FD001.txt not found: skipping test RMSE.")
true_rul = pd.read_csv(rul_file, header=None)
true_rul = true_rul.iloc[:, 0]

rmse = np.sqrt(mean_squared_error(true_rul, predictions))

print("RMSE on Test Data:", rmse)