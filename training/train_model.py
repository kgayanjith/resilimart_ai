from pathlib import Path
import numpy as np
import pandas as pd
from app.linear_model import (
    CustomLinearRegression,
    make_features,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

base = Path(__file__).resolve().parent.parent
csv_path = base / "data" / "global_supply_chain_disruption_v1.csv"
model_path = base / "models" / "delay_model.json"

df = pd.read_csv(csv_path)
df = df[df["Transportation_Mode"] == "Sea"].copy()
print("Sea rows:", len(df))

df["Disruption_Event"] = df["Disruption_Event"].fillna("None")
df = df[df["Disruption_Event"] != "None"].copy()

df["disruption_type"] = df["Disruption_Event"].replace({
    "Geopolitical Conflict (Route Diversion)": "Geopolitical Conflict",
    "Severe Weather (Typhoon/Storm)": "Severe Weather"
})

print("Disrupted sea rows:", len(df))
print(df["disruption_type"].value_counts())
print("Lead time range:", df["Scheduled_Lead_Time_Days"].min(), "to", df["Scheduled_Lead_Time_Days"].max())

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

model = CustomLinearRegression(learning_rate=0.1, epochs=2000)
model.fit(X_train, y_train)

print("Loss at epoch 1:", round(model.loss_history[0], 4))
print("Loss at epoch 2000:", round(model.loss_history[-1], 4))

train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

print("Train MAE:", round(mean_absolute_error(y_train, train_pred), 3))
print("Test MAE:", round(mean_absolute_error(y_test, test_pred), 3))
print("Test RMSE:", round(root_mean_squared_error(y_test, test_pred), 3))
print("Test R2:", round(r2_score(y_test, test_pred), 3))

Xb_check = np.hstack([np.ones((len(X_train), 1)), (X_train - model.mean) / model.std])
exact_weights = np.linalg.lstsq(Xb_check, y_train, rcond=None)[0]
print("Gradient descent weights:", np.round(model.weights, 3))
print("Exact solution weights:  ", np.round(exact_weights, 3))

model.save(model_path)
print("Model saved to", model_path)