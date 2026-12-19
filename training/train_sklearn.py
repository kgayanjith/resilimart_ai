from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from app.linear_model import (
    CustomLinearRegression,
    make_features,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

base = Path(__file__).resolve().parent.parent
csv_path = base / "data" / "global_supply_chain_disruption_v1.csv"
custom_path = base / "models" / "delay_model.json"
sklearn_path = base / "models" / "sklearn_model.pkl"

df = pd.read_csv(csv_path)
df = df[df["Transportation_Mode"] == "Sea"].copy()
df["Disruption_Event"] = df["Disruption_Event"].fillna("None")
df = df[df["Disruption_Event"] != "None"].copy()

df["disruption_type"] = df["Disruption_Event"].replace({
    "Geopolitical Conflict (Route Diversion)": "Geopolitical Conflict",
    "Severe Weather (Typhoon/Storm)": "Severe Weather"
})

X = make_features(
    df["disruption_type"].tolist(),
    df["Scheduled_Lead_Time_Days"].tolist()
)
y = df["Delay_Days"].to_numpy(dtype=float)

np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(len(X) * 0.8)
train_idx = indices[:split]
test_idx = indices[split:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

custom = CustomLinearRegression.load(custom_path)
custom_pred = custom.predict(X_test)

print("Custom Linear Regression")
print("MAE:", round(mean_absolute_error(y_test, custom_pred), 3))
print("RMSE:", round(root_mean_squared_error(y_test, custom_pred), 3))
print("R2:", round(r2_score(y_test, custom_pred), 3))

print("Random Forest (scikit-learn)")
print("MAE:", round(mean_absolute_error(y_test, rf_pred), 3))
print("RMSE:", round(root_mean_squared_error(y_test, rf_pred), 3))
print("R2:", round(r2_score(y_test, rf_pred), 3))

joblib.dump(rf, sklearn_path)
print("Model saved to", sklearn_path)