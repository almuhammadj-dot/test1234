import pandas as pd
import joblib
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

X_test = pd.read_csv("data/processed/X_test_scaled.csv")
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

model = joblib.load("models/model.pkl")
y_pred = model.predict(X_test)

predictions = pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred
})

predictions.to_csv("data/predictions.csv", index=False)

scores = {
    "mse": float(mean_squared_error(y_test, y_pred)),
    "rmse": float(mean_squared_error(y_test, y_pred) ** 0.5),
    "mae": float(mean_absolute_error(y_test, y_pred)),
    "r2": float(r2_score(y_test, y_pred))
}

with open("metrics/scores.json", "w", encoding="utf-8") as f:
    json.dump(scores, f, indent=2)

print("Évaluation terminée")
print(scores)
