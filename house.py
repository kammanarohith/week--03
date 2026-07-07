import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("USA Housing Dataset.csv")

print(df)

# ==========================
# Data Cleaning
# ==========================
print("\nChecking for Missing Values")
print(df.isnull().sum())

print("\nChecking for Duplicate Rows")
print(df.duplicated().sum())

print("\nRows with Price = 0")
print((df["price"] == 0).sum())

# Remove rows where price is 0
df = df[df["price"] > 0]

# ==========================
# Feature Engineering
# ==========================
df["date"] = pd.to_datetime(df["date"])

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# Drop unnecessary columns
df.drop(["date", "country"], axis=1, inplace=True)

# ==========================
# Label Encoding
# ==========================
categorical_columns = ["city", "statezip", "street"]

encoders = {}

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# ==========================
# Split Features and Target
# ==========================
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Model
# ==========================
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# Predictions
# ==========================
predictions = model.predict(X_test)

# ==========================
# Evaluation
# ==========================
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5

print("\nModel Performance")
print("---------------------------")
print("R² Score :", r2)
print("MAE      :", mae)
print("MSE      :", mse)
print("RMSE     :", rmse)

# ==========================
# Save Model & Preprocessing Objects
# ==========================
joblib.dump(model, "house_price_model.joblib")
joblib.dump(encoders, "label_encoders.joblib")
joblib.dump(list(X.columns), "feature_columns.joblib")

print("\nFiles Saved Successfully!")
print("✔ house_price_model.joblib")
print("✔ label_encoders.joblib")
print("✔ feature_columns.joblib")

# ==========================
# Test Loading the Model
# ==========================
loaded_model = joblib.load("house_price_model.joblib")

print("\nLoaded Model:")
print(type(loaded_model))

# ==========================
# Plot Actual vs Predicted
# ==========================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.show()