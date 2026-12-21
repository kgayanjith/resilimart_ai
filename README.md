# ResiliMart AI Service

The AI service of **ResiliMart**, a supply chain risk platform built as an MSc final year project. The service checks whether a disruption (a storm, a port problem or a conflict) is close to a shipment, and if it is, it predicts how many days the shipment may be late.

The main web platform (Laravel, Vue.js, MySQL) is in a separate repository: [resilimart-erp](https://github.com/kgayanjith/resilimart-erp). The platform is live at [resilimart.online](https://resilimart.online).

> Status: the AI service is finished and can be tested on its own with FastAPI and Postman. Connecting it to the Laravel backend is the next step.

## How it works

1. A client sends shipments (location, shipping date, expected arrival date) and disruptions (location, type, optional title).
2. The service works out the trip length from the two dates.
3. It calculates the distance between each shipment and each disruption with the haversine formula.
4. If a disruption is within 500 km, the shipment is marked as affected.
5. Two models predict the delay in days from the disruption type and the trip length.
6. The final delay is the average of the two predictions, and a risk level is given.
7. If a shipment is near more than one disruption, the one with the highest delay is reported.

### The two models

| Model | Description |
|---|---|
| Custom linear regression | Written from scratch with NumPy and trained with gradient descent |
| Random Forest | scikit learn Random Forest Regressor with 200 trees, trained on the same data (not pretrained) |

### Risk level

| Final delay | Risk level |
|---|---|
| 0 days | None |
| Less than 4 days | Low |
| 4 days to less than 9 days | Medium |
| 9 days or more | High |

## Tech stack

Python 3.11, FastAPI, Uvicorn, Pydantic, NumPy, pandas, scikit learn, joblib

## Project structure

```
resilimart_ai/
  data/
    global_supply_chain_disruption_v1.csv
  models/
    delay_model.json
    sklearn_model.pkl
  training/
    __init__.py
    train_model.py
    train_sklearn.py
    test_accuracy.py
  app/
    __init__.py
    main.py
    schemas.py
    predictor.py
    geo.py
    custom_model.py
  requirements.txt
  README.md
  .gitignore
```

## Setup

### 1. Requirements

Python 3.11 and git. On a Mac, Python 3.11 can be installed with `brew install python@3.11`.

### 2. Clone the repository

```
git clone https://github.com/kgayanjith/resilimart_ai.git
cd YOUR_REPO
```

### 3. Create and activate a virtual environment

```
python3.11 -m venv venv
source venv/bin/activate
python --version
```

The version should be 3.11.x. On Windows, activate with `venv\Scripts\activate`.

If your terminal shows `(base)`, you are in an Anaconda environment. Run `conda deactivate` first, then activate `venv`.

### 4. Install the packages

```
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Add the dataset

The dataset and the trained models are not stored in the repository. Download `global_supply_chain_disruption_v1.csv` and place it in the `data` folder.

```
cp ~/Downloads/global_supply_chain_disruption_v1.csv data/
```

### 6. Train the models

Run these from the project root folder. Use `python -m` as shown, so that the `app` package is found.

```
python -m training.train_model
python -m training.train_sklearn
```

This creates `models/delay_model.json` and `models/sklearn_model.pkl`. The service cannot start without them.

### 7. Check the accuracy (optional)

```
python -m training.test_accuracy
```

This tests both models on 212 rows that were not used in training, and prints the error measures and a sample of real against predicted delays.

## Run the service

```
uvicorn app.main:app --reload --port 8001
```

The service runs at `http://127.0.0.1:8001`.

Open `http://127.0.0.1:8001/docs` for the FastAPI test page. It is made automatically, and you can try every endpoint from the browser.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Checks that the service is running |
| `/predict` | POST | One shipment and one disruption |
| `/predict/batch` | POST | Many shipments and many disruptions in one request |

### Request fields

| Field | Type | Notes |
|---|---|---|
| shipment.lat, shipment.lon | number | Latitude between -90 and 90, longitude between -180 and 180 |
| shipment.shipment_date | date | For example `2026-12-10` |
| shipment.estimated_arrival | date | Must be after the shipment date |
| disruption.lat, disruption.lon | number | Same ranges as above |
| disruption.type | text | `Port Congestion`, `Geopolitical Conflict` or `Severe Weather` |
| disruption.title | text | Optional, for example a storm name |

In the batch endpoint, every shipment and every disruption also needs an integer `id`.

### Example: POST /predict

```json
{
  "shipment": {
    "lat": 31.2304,
    "lon": 121.4737,
    "shipment_date": "2026-12-10",
    "estimated_arrival": "2026-12-30"
  },
  "disruption": {
    "lat": 30.0,
    "lon": 122.1,
    "type": "Severe Weather",
    "title": "Tropical Cyclone Yani"
  }
}
```

Response:

```json
{
  "affected": true,
  "message": "Tropical Cyclone Yani (Severe Weather), 149 km from your vessel, 20 day trip. Predicted delay 5.8 days.",
  "disruption_title": "Tropical Cyclone Yani",
  "disruption_type": "Severe Weather",
  "distance_km": 149.4,
  "lead_time_days": 20,
  "custom_delay_days": 5.6,
  "sklearn_delay_days": 6.1,
  "predicted_delay_days": 5.8,
  "risk_level": "Medium",
  "predicted_at": "2026-12-19T20:51:20.054665+05:30"
}
```

### Example: POST /predict/batch

```json
{
  "shipments": [
    { "id": 1, "lat": 31.2304, "lon": 121.4737, "shipment_date": "2026-12-10", "estimated_arrival": "2026-12-30" },
    { "id": 2, "lat": 51.9244, "lon": 4.4777, "shipment_date": "2026-12-10", "estimated_arrival": "2027-01-05" }
  ],
  "disruptions": [
    { "id": 10, "lat": 30.0, "lon": 122.1, "type": "Severe Weather", "title": "Tropical Cyclone Yani" }
  ]
}
```

The response has one result for each shipment. A shipment with no disruption inside the distance limit gets `affected: false`, a delay of 0, and a message that names the nearest disruption.

### Response fields

| Field | Meaning |
|---|---|
| affected | True if a disruption is inside the distance limit |
| message | A short sentence for the dashboard |
| disruption_title, disruption_type | The disruption that was reported |
| distance_km | Distance between the shipment and the disruption |
| lead_time_days | Days between the shipping date and the expected arrival |
| custom_delay_days, sklearn_delay_days | Prediction of each model |
| predicted_delay_days | Final prediction, the average of both models |
| risk_level | None, Low, Medium or High |
| predicted_at | Time of the prediction in Sri Lanka time |

## Test with Postman or curl

**Postman:** create a POST request to `http://127.0.0.1:8001/predict`, choose Body, raw and JSON, paste a request from above and press Send.

**curl:**

```
curl -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"shipment":{"lat":31.2304,"lon":121.4737,"shipment_date":"2026-12-10","estimated_arrival":"2026-12-30"},"disruption":{"lat":30.0,"lon":122.1,"type":"Severe Weather","title":"Tropical Cyclone Yani"}}'
```

**Quick checks:**

| Test | Expected |
|---|---|
| Disruption at 30.0 North and 122.1 East, vessel near Shanghai | Affected, about 149 km |
| Geopolitical Conflict at Rotterdam, same vessel | Not affected, about 8,927 km, delay 0 |
| A disruption type that is not in the list | Error 422 |
| A request without an arrival date | Error 422 |

## Model results

Tested on 212 rows that were kept aside from the dataset (20 percent of the data, random seed 42).

| Predictor | MAE (days) | R squared | Accuracy % | Within 2 days % |
|---|---|---|---|---|
| Baseline, average delay of each type | 2.033 | 0.754 | 73.5 | 56.1 |
| Custom linear regression | 2.042 | 0.755 | 73.3 | 55.2 |
| Random Forest | 2.022 | 0.774 | 73.6 | 60.4 |
| Average of both (final) | 2.001 | 0.773 | 73.9 | 59.0 |

The disruption type explains most of the delay, so the machine learning models are only slightly better than a simple table of averages. The dataset limits the accuracy. Your numbers may differ slightly depending on your scikit learn version.

## Settings you can change

| Setting | File | Default |
|---|---|---|
| Distance limit for an affected shipment | `RADIUS_KM` in `app/main.py` | 500 km |
| Allowed trip length for the models | `LEAD_MIN`, `LEAD_MAX` in `app/custom_model.py` | 8 and 38 days |
| Risk level limits | `risk_level` in `app/predictor.py` | 4 and 9 days |
| Time zone of `predicted_at` | `COLOMBO` in `app/main.py` | Asia/Colombo |

The trip length is limited to the range seen in the training data, so an unusual date cannot push the models outside what they have learned.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'app.custom_model'` | Run from the project root with `python -m training.train_model`. Check that `app/__init__.py` and `app/custom_model.py` exist. |
| `FileNotFoundError` for `delay_model.json` or `sklearn_model.pkl` | The models are not trained yet. Run the two training commands. |
| `InconsistentVersionWarning` or an error when loading `sklearn_model.pkl` | The model was saved with another scikit learn version. Use one environment for training and running, and train the models again. |
| The prompt shows `(base)` | You are in Anaconda. Run `conda deactivate`, then `source venv/bin/activate`. |
| Error 422 | Check the disruption type spelling, the dates, and the latitude and longitude ranges. |
| `Address already in use` | Use another port, for example `--port 8002`. |

## Known limits

1. The models use only the disruption type and the trip length, and the dataset looks like it was made for practice, so the accuracy is limited.
2. The 500 km distance limit is an assumption, and a storm is treated as one point.
3. The service does not yet refuse a request where the arrival date is before the shipping date. Check the dates before sending.
4. Disruption data for storms is planned to come from NASA EONET, whose positions can be a few days old. Port and conflict events need other sources.

## Planned work

1. Connect the Laravel backend to this service and run the four hour job.
2. Save every prediction and the actual delay when a shipment arrives.
3. Use vessel speed from an AIS service and fresher storm data.
4. Train the models again on real past shipment data.

## Connecting from Laravel (planned)

Laravel will send the same JSON to the batch endpoint. Add this to the Laravel `.env` file:

```
AI_SERVICE_URL=http://127.0.0.1:8001
```

Then call `POST {AI_SERVICE_URL}/predict/batch` from the scheduled job, and save the returned delay, risk level and message on each shipment.

## Author

B.G.K Gayanjith, MSc in Artificial Intelligence, final year project.
