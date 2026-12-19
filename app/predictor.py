from pathlib import Path
import numpy as np
import joblib
from app.linear_model import CustomLinearRegression, make_features, LEAD_MIN, LEAD_MAX

base = Path(__file__).resolve().parent.parent

custom_model = CustomLinearRegression.load(base / "models" / "delay_model.json")
sklearn_model = joblib.load(base / "models" / "sklearn_model.pkl")

def predict_many(disruption_type, lead_times):
    leads = np.clip(np.array(lead_times, dtype=float), LEAD_MIN, LEAD_MAX)
    X = make_features([disruption_type] * len(leads), leads)
    custom_days = np.clip(custom_model.predict(X), 0, None)
    sklearn_days = np.clip(sklearn_model.predict(X), 0, None)
    final_days = (custom_days + sklearn_days) / 2
    return np.round(custom_days, 1), np.round(sklearn_days, 1), np.round(final_days, 1)

def predict_both(disruption_type, lead_time):
    c, s, f = predict_many(disruption_type, [lead_time])
    return float(c[0]), float(s[0]), float(f[0])

def risk_level(days):
    if days == 0:
        return "None"
    if days < 4:
        return "Low"
    if days < 9:
        return "Medium"
    return "High"