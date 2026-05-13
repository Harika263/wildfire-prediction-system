import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# =====================================
# LOAD PROCESSED DATASET
# =====================================

df = pd.read_csv(
    "dataset/processed/processed_fire_data.csv"
)

print("Processed Dataset Loaded")
print(df.head())

# =====================================
# FEATURES & TARGET
# =====================================

X = df[['brightness', 'confidence', 'month']]

y = df['fire_risk']

# =====================================
# SPLIT DATA
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# =====================================
# CREATE MODEL
# =====================================

model = RandomForestClassifier()

# =====================================
# TRAIN MODEL
# =====================================

model.fit(X_train, y_train)

print("Model Training Completed")

# =====================================
# PREDICTIONS
# =====================================

y_pred = model.predict(X_test)

# =====================================
# CHECK ACCURACY
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# =====================================
# SAVE MODEL
# =====================================

joblib.dump(
    model,
    "model/wildfire_model.pkl"
)

print("Model Saved Successfully")