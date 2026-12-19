import json
import numpy as np

CATEGORIES = ["Geopolitical Conflict", "Severe Weather"]
LEAD_MIN = 8
LEAD_MAX = 38

def make_features(disruption_types, lead_times):
    rows = []
    for t, l in zip(disruption_types, lead_times):
        dummies = [1 if t == c else 0 for c in CATEGORIES]
        rows.append(dummies + [l])
    return np.array(rows, dtype=float)

class CustomLinearRegression:
    def __init__(self, learning_rate=0.1, epochs=2000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.mean = None
        self.std = None
        self.loss_history = []

    def scale(self, X):
        return (X - self.mean) / self.std

    def add_bias(self, X):
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X, y):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1
        Xb = self.add_bias(self.scale(X))
        n = Xb.shape[0]
        self.weights = np.zeros(Xb.shape[1])
        self.loss_history = []
        for _ in range(self.epochs):
            predictions = Xb @ self.weights
            error = predictions - y
            gradient = (2 / n) * (Xb.T @ error)
            self.weights = self.weights - self.learning_rate * gradient
            self.loss_history.append(float(np.mean(error ** 2)))

    def predict(self, X):
        Xb = self.add_bias(self.scale(X))
        return Xb @ self.weights

    def save(self, path):
        data = {
            "weights": self.weights.tolist(),
            "mean": self.mean.tolist(),
            "std": self.std.tolist()
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        model = cls()
        model.weights = np.array(data["weights"])
        model.mean = np.array(data["mean"])
        model.std = np.array(data["std"])
        return model

def mean_absolute_error(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))

def root_mean_squared_error(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot)