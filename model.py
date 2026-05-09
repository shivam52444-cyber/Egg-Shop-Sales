import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import os
import joblib

# from preprocessing import df

# ensure datetime index
df= pd.read_csv("D:/DATA science projects/timeseries/train_egg_sales.csv", sep=";")
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

os.makedirs("models", exist_ok=True)

# Train SARIMA model
model = ARIMA(df, order=(0,1,1), seasonal_order=(0,1,1,7))
model_fit = model.fit()

joblib.dump(model_fit, "models/sarima_v1.pkl")

print("Model saved successfully")