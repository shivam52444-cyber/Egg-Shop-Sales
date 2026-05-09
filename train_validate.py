import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

from preprocessing import df

# =========================
# Setup
# =========================
os.makedirs("logs", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

logging.basicConfig(
    filename='logs/train.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

try:
    logging.info("Training started")

    # Split
    train = df.iloc[:-1000]
    val = df.iloc[-1000:]

    # Model
    model = ARIMA(train, order=(0,1,1), seasonal_order=(0,1,1,7))
    model_fit = model.fit()

    logging.info(model_fit.summary())

    # Forecast
    forecast = model_fit.forecast(steps=len(val))
    forecast = pd.Series(forecast, index=val.index)

    # Metrics
    mae = mean_absolute_error(val['Egg Sales'], forecast)
    rmse = np.sqrt(mean_squared_error(val['Egg Sales'], forecast))

    logging.info(f"MAE: {mae}")
    logging.info(f"RMSE: {rmse}")

    # Save residual plot
    residuals = val['Egg Sales'] - forecast

    plt.figure(figsize=(12,5))
    plt.plot(residuals)
    plt.axhline(0, linestyle='--')
    plt.savefig("outputs/residuals.png")
    plt.close()

    # Save forecast plot
    plt.figure(figsize=(12,5))
    plt.plot(val.index, val, label="Actual")
    plt.plot(val.index, forecast, label="Forecast")
    plt.legend()
    plt.savefig("outputs/validation_forecast.png")
    plt.close()

    logging.info("Training completed")

except Exception as e:
    logging.error(f"Error in training: {str(e)}")