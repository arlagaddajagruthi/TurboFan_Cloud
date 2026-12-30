# TurboFan Remaining Useful Life API

Estimates how many cycles a turbofan engine has left, using a Random Forest regressor trained on the FD001 subset of NASA C-MAPSS.

## API
- `POST /predict`: takes `engine_id`, `op1`–`op3` and `sensor1`–`sensor21`; returns predicted RUL, status and alert
- `GET /history`: past predictions from Azure Table Storage

| Predicted RUL (cycles) | Status |
|---|---|
| above 200 | Healthy |
| 101–200 | Warning |
| 100 or below | Critical |

## Run
1. `pip install -r requirements.txt`
2. Edit the data paths in `train_model.py`, then run it to create the model.
3. Optionally set `AZURE_STORAGE_CONNECTION_STRING`.
4. `python app.py`

## Known limitations
- Missing sensor values are filled with random numbers, so send all 21 for a meaningful result.
- The validation split is by row, not by engine, which can make validation scores optimistic.
