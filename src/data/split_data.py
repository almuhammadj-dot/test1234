import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "silica_concentrate"

df = pd.read_csv("data/raw/raw.csv")

# Garder uniquement les colonnes numériques
df = df.select_dtypes(include=["number"])

# Vérification
if TARGET not in df.columns:
    raise ValueError(f"La cible '{TARGET}' est introuvable après filtrage numérique. Colonnes restantes: {list(df.columns)}")

X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_frame(name=TARGET).to_csv("data/processed/y_train.csv", index=False)
y_test.to_frame(name=TARGET).to_csv("data/processed/y_test.csv", index=False)

print("Split terminé")
print("Colonnes de X :", list(X.columns))
print("Type de y :", y.dtype)