import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

X_train = pd.read_csv("data/processed/X_train_scaled.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

best_params = joblib.load("models/best_params.pkl")

model = RandomForestRegressor(random_state=42, **best_params)
model.fit(X_train, y_train)

joblib.dump(model, "models/model.pkl")

print("Entraînement terminé")
