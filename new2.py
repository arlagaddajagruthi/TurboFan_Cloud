import requests

url = "https://turbofan-api.yellowsmoke-6b9355ae.eastus.azurecontainerapps.io/predict"

data = {
    "op_setting_1": 0.1,
    "op_setting_2": 0.2,
    "op_setting_3": 0.3,
    "sensor_1": 1,
    "sensor_2": 2,
    "sensor_3": 3,
    "sensor_4": 4,
    "sensor_5": 5,
    "sensor_6": 6,
    "sensor_7": 7,
    "sensor_8": 8,
    "sensor_9": 9,
    "sensor_10": 10,
    "sensor_11": 11,
    "sensor_12": 12,
    "sensor_13": 13,
    "sensor_14": 14,
    "sensor_15": 15,
    "sensor_16": 16,
    "sensor_17": 17,
    "sensor_18": 18,
    "sensor_19": 19,
    "sensor_20": 20,
    "sensor_21": 21
}

response = requests.post(url, json=data)
print(response.json())