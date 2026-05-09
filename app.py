import os
import logging
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from functools import lru_cache

from preprocessing import df
from model_loader import load_model
from gunicorn import util
from gunicorn.app.base import Application
# =========================
# Setup
# =========================
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

app = FastAPI(title="Egg Sales API")

# =========================
# Middleware (logging)
# =========================
@app.middleware("http")
async def log_requests(request: Request, call_next):
    logging.info(f"Request: {request.method} {request.url}")
    response = await call_next(request)
    logging.info(f"Response status: {response.status_code}")
    return response

# =========================
# Load model once
# =========================
model = load_model()

# =========================
# Prepare data
# =========================
# df['Date'] = pd.to_datetime(df['Date'])
# df.set_index('Date', inplace=True)

# =========================
# Schemas
# =========================
class PredictionRequest(BaseModel):
    days: int = Field(..., ge=1, le=56)

# =========================
# Cached forecast
# =========================
@lru_cache(maxsize=10)
def cached_forecast(days: int):
    forecast = model.forecast(steps=days)
    dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=days)

    return [
        {"date": str(d), "prediction": float(p)}
        for d, p in zip(dates, forecast)
    ]

# =========================
# ENDPOINTS
# =========================

# ---- Summary ----
@app.get("/summary")
def summary():
    try:
        total = df['Egg Sales'].sum()
        yearly = df['Egg Sales'].resample('Y').sum()

        return {
            "total_sales": float(total),
            "yearly": {str(k.year): float(v) for k, v in yearly.items()}
        }
    except Exception as e:
        logging.error(str(e))
        raise HTTPException(500, "Summary failed")


# ---- Prediction ----
@app.post("/prediction")
def prediction(req: PredictionRequest):
    try:
        return cached_forecast(req.days)
    except Exception as e:
        logging.error(str(e))
        raise HTTPException(500, "Prediction failed")


# ---- Monthly ----
@app.get("/monthly_summary")
def monthly_summary():
    try:
        monthly = df['Egg Sales'].groupby(df.index.month).mean()

        return {
            "avg_per_month": {str(k): float(v) for k, v in monthly.items()},
            "max_month": int(monthly.idxmax()),
            "min_month": int(monthly.idxmin())
        }
    except Exception as e:
        logging.error(str(e))
        raise HTTPException(500, "Monthly summary failed")


# ---- Yearly ----
@app.get("/yearly_summary")
def yearly_summary():
    try:
        yearly = df['Egg Sales'].resample('Y').sum()

        return {
            "yearly_sales": {str(k.year): float(v) for k, v in yearly.items()},
            "max_year": yearly.idxmax().year,
            "min_year": yearly.idxmin().year
        }
    except Exception as e:
        logging.error(str(e))
        raise HTTPException(500, "Yearly summary failed")
    
from fastapi.responses import StreamingResponse
import io
import matplotlib.pyplot as plt

@app.get("/visual/yearly_line")
def yearly_line_chart():
    try:
        # Aggregate yearly total sales
        yearly = df['Egg Sales'].resample('Y').sum()

        # Create plot
        plt.figure(figsize=(10,5))
        plt.plot(yearly.index.year, yearly.values, marker='o')
        plt.title("Yearly Egg Sales")
        plt.xlabel("Year")
        plt.ylabel("Total Sales")
        plt.grid()

        # Save to memory (NOT disk)
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close()
        buf.seek(0)

        return StreamingResponse(buf, media_type="image/png")

    except Exception as e:
        logging.error(str(e))
        raise HTTPException(500, "Failed to generate chart")