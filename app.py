from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import uuid
from datetime import datetime
import os
import json
from azure.data.tables import TableServiceClient

app = Flask(__name__)
CORS(app)

# Load ML model
model = joblib.load("rul_model.pkl")

# Training-set medians for inputs a request leaves out
with open("defaults.json") as f:
    defaults = json.load(f)

# Azure Table connection
connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")

table_client = None

if connection_string:
    table_service = TableServiceClient.from_connection_string(connection_string)
    table_client = table_service.get_table_client(table_name="predictions")


@app.route("/")
def home():
    return "Turbofan API running!"


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.json

        feature_names = model.feature_names_in_

        formatted_data = {}
        imputed = []

        for feature in feature_names:
            # Requests use short names: op_setting_1 -> op1, sensor_1 -> sensor1
            key = feature.replace("op_setting_", "op").replace("sensor_", "sensor")
            value = data.get(key)

            if value is None:
                value = defaults[feature]
                imputed.append(key)

            formatted_data[feature] = value

        input_df = pd.DataFrame([formatted_data])

        prediction = float(model.predict(input_df)[0])

        # ---------- HEALTH STATUS ----------
        if prediction > 200:
            status = "Healthy"
            alert = "Engine operating normally"

        elif prediction > 100:
            status = "Warning"
            alert = "Maintenance recommended soon"

        else:
            status = "Critical"
            alert = "Immediate maintenance required"

        # ---------- STORE HISTORY ----------
        if table_client:

            entity = {
                "PartitionKey": "engine",
                "RowKey": str(uuid.uuid4()),
                "EngineID": str(data.get("engine_id", "1")),
                "Prediction": prediction,
                "Status": status,
                "Timestamp": datetime.utcnow().isoformat()
            }

            table_client.create_entity(entity)

        return jsonify({
            "Predicted_RUL": prediction,
            "Engine_Status": status,
            "Alert": alert,
            "Imputed_Inputs": imputed
        })

    except Exception as e:

        print("Prediction error:", e)

        return jsonify({"error": str(e)})


# ---------- HISTORY API ----------
@app.route("/history", methods=["GET"])
def history():

    if not table_client:
        return jsonify([])

    entities = table_client.list_entities()

    results = []

    for e in entities:

        results.append({
            "engine": e.get("EngineID"),
            "prediction": e.get("Prediction"),
            "status": e.get("Status"),
            "time": e.get("Timestamp")
        })

    return jsonify(results)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)