import requests

data = {
    "op_setting_1": 0.0,
    "op_setting_2": 0.0,
    "op_setting_3": 100.0,
}

for i in range(1, 22):
    data[f"sensor_{i}"] = 50

response = requests.post("http://127.0.0.1:5000/predict", json=data)

print(response.json())