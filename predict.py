import os
import logging
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from preprocessing import df

# =========================
# Setup
# =========================
os.makedirs("outputs", exist_ok=True)

logging.basicConfig(
    filename='logs/predict.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

try:
    logging.info("Prediction started")

    # Train on full data
    model = ARIMA(df, order=(0,1,1), seasonal_order=(0,1,1,7))
    model_fit = model.fit()

    # Forecast future (e.g., 30 days)
    forecast = model_fit.forecast(steps=30)

    forecast_df = pd.DataFrame({
        "Date": pd.date_range(start=df.index[-1], periods=30, freq='D'),
        "Forecast": forecast.values
    })

    forecast_df.to_csv("outputs/future_forecast.csv", index=False)

    logging.info("Prediction saved to outputs/future_forecast.csv")

except Exception as e:
    logging.error(f"Error in prediction: {str(e)}")