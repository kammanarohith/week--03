import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
df=pd.read_csv("USA Housing Dataset.csv")
print(df)
print("Checking For Missing Values")
print(df.isnull().sum())
print("Checking for duplicates")
print(df.duplicated().sum())
print((df["price"]==0).sum())
df=df[df["price"]>0]

df["date"]=pd.to_datetime(df["date"])
df["year"]=df["date"].dt.year
df["month"]=df["date"].dt.month
print(df.columns)
df.drop("date",axis=1,inplace=True)
df.drop("country",axis=1,inplace=True)

encoder=LabelEncoder()
categorical_columns=["city","statezip","street"]
for col in categorical_columns:
    df[col]=encoder.fit_transform(df[col])

X=df.drop("price",axis=1)
y=df["price"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=RandomForestRegressor(n_estimators=200,random_state=42)
model.fit(X_train,y_train)
predictions=model.predict(X_test)
 
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = mse ** 0.5

print("R² Score :", r2)
print("MAE :", mae)
print("MSE :", mse)
print("RMSE :", rmse)

plt.figure(figsize=(8,6))
plt.scatter(y_test,predictions,color='red')
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()