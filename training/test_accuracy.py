from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from app.linear_model import (
    CustomLinearRegression,
    make_features,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

base = Path(__file__).resolve().parent.parent
csv_path = base / "data" / "global_supply_chain_disruption_v1.csv"

custom_model = CustomLinearRegression.load(base / "models" / "delay_model.json")
sklearn_model = joblib.load(base / "models" / "sklearn_model.pkl")

df = pd.read_csv(csv_path)
df = df[df["Transportation_Mode"] == "Sea"].copy()
df["Disruption_Event"] = df["Disruption_Event"].fillna("None")
df = df[df["Disruption_Event"] != "None"].copy()

df["disruption_type"] = df["Disruption_Event"].replace({
    "Geopolitical Conflict (Route Diversion)": "Geopolitical Conflict",
    "Severe Weather (Typhoon/Storm)": "Severe Weather"
})

df = df.reset_index(drop=True)
print("Disrupted sea rows used:", len(df))

X = make_features(
    df["disruption_type"].tolist(),
    df["Scheduled_Lead_Time_Days"].tolist()
)
y = df["Delay_Days"].to_numpy(dtype=float)

np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(len(X) * 0.8)
test_idx = indices[split:]

X_test = X[test_idx]
y_test = y[test_idx]
types_test = df["disruption_type"].to_numpy()[test_idx]
leads_test = df["Scheduled_Lead_Time_Days"].to_numpy()[test_idx]

custom_pred = np.clip(custom_model.predict(X_test), 0, None)
sklearn_pred = np.clip(sklearn_model.predict(X_test), 0, None)
final_pred = (custom_pred + sklearn_pred) / 2

print("Test rows (20 percent split, never used for training):", len(test_idx))

def level(days):
    if days == 0:
        return "None"
    if days < 4:
        return "Low"
    if days < 9:
        return "Medium"
    return "High"

actual_level = np.array([level(d) for d in y_test])

def report(name, pred):
    error = pred - y_test
    abs_error = np.abs(error)
    pred_level = np.array([level(round(d, 1)) for d in pred])
    return {
        "Model": name,
        "MAE": round(mean_absolute_error(y_test, pred), 3),
        "RMSE": round(root_mean_squared_error(y_test, pred), 3),
        "R2": round(r2_score(y_test, pred), 3),
        "Accuracy %": round(float((1 - abs_error.sum() / y_test.sum()) * 100), 1),
        "Within 1 day %": round(float(np.mean(abs_error <= 1) * 100), 1),
        "Within 2 days %": round(float(np.mean(abs_error <= 2) * 100), 1),
        "Within 3 days %": round(float(np.mean(abs_error <= 3) * 100), 1),
        "Risk level %": round(float(np.mean(pred_level == actual_level) * 100), 1)
    }

summary = pd.DataFrame([
    report("Custom Linear Regression", custom_pred),
    report("Random Forest", sklearn_pred),
    report("Average of both", final_pred)
])

print()
print("Overall accuracy on test rows")
print(summary.to_string(index=False))

compare = pd.DataFrame({
    "disruption_type": types_test,
    "lead_time": leads_test,
    "actual_delay": y_test,
    "custom": np.round(custom_pred, 1),
    "forest": np.round(sklearn_pred, 1),
    "average": np.round(final_pred, 1)
})
compare["abs_error"] = np.round(np.abs(compare["average"] - compare["actual_delay"]), 1)

print()
print("Accuracy by disruption type")
rows = []
for t in sorted(set(types_test)):
    mask = types_test == t
    e = np.abs(final_pred[mask] - y_test[mask])
    rows.append({
        "Disruption type": t,
        "Rows": int(mask.sum()),
        "Actual mean": round(float(y_test[mask].mean()), 2),
        "Predicted mean": round(float(final_pred[mask].mean()), 2),
        "MAE": round(float(e.mean()), 2),
        "Accuracy %": round(float((1 - e.sum() / y_test[mask].sum()) * 100), 1),
        "Within 2 days %": round(float(np.mean(e <= 2) * 100), 1),
        "Risk level %": round(float(np.mean(np.array([level(round(d, 1)) for d in final_pred[mask]]) == actual_level[mask]) * 100), 1)
    })
print(pd.DataFrame(rows).to_string(index=False))

print()
print("Sample of 15 test rows: actual delay in CSV vs predicted")
print(compare.head(15).to_string(index=False))

print()
print("Worst 5 predictions")
print(compare.sort_values("abs_error", ascending=False).head(5).to_string(index=False))