# 📊 Egg Sales Forecasting API (Time Series + FastAPI)

## 🚀 Overview

This project builds a complete **end-to-end time series forecasting system** for egg sales data, including:

* Exploratory Data Analysis (EDA)
* Time series modeling using **SARIMA**
* Forecasting future sales
* Serving insights via a **FastAPI-based API**
* Dynamic visualization endpoints

The system is designed as a **modular pipeline** with separate components for visualization, training, and prediction.

---

## 🧠 Problem Statement

Given historical egg sales data, the goal is to:

* Identify **trend and seasonality**
* Build a forecasting model
* Serve:

  * Summary insights
  * Forecast predictions (up to 56 days)
  * Monthly & yearly analytics
  * Visual insights via API

---

## 🏗️ Project Structure

```
project/
│
├── preprocessing.py        # Data loading & cleaning
├── visualize.py           # EDA + plot generation
├── train_model.py         # Train and save SARIMA model
├── model_loader.py        # Load trained model
├── app.py                 # FastAPI application
│
├── models/
│   └── sarima_v1.pkl      # Saved model
│
├── outputs/
│   └── plots/             # Generated plots
│
├── logs/
│   └── app.log            # Logs
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Tech Stack

* Python
* Pandas, NumPy
* Statsmodels (SARIMA)
* Matplotlib / Seaborn
* FastAPI
* Pydantic
* Uvicorn (local server)

---

## 📈 Model

Model used:

```
SARIMA(0,1,1)(0,1,1,7)
```

### Why this model?

* `d=1` → removes trend
* `D=1, s=7` → captures weekly seasonality
* MA terms → capture short-term + seasonal shocks

---

## 🛠️ Setup Instructions

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd project
```

---

### 2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Train the model (run once)

```bash
python train_model.py
```

---

### 5. Run the API

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## 🌐 API Endpoints

---

### 🔹 1. Summary

```
GET /summary
```

Returns:

* Total sales
* Year-wise sales

---

### 🔹 2. Prediction

```
POST /prediction
```

Body:

```json
{
  "days": 30
}
```

* Max limit: **56 days**

---

### 🔹 3. Monthly Summary

```
GET /monthly_summary
```

Returns:

* Average sales per month
* Best month
* Worst month

---

### 🔹 4. Yearly Summary

```
GET /yearly_summary
```

Returns:

* Total sales per year
* Best year
* Worst year

---

### 🔹 5. Yearly Visualization

```
GET /visual/yearly_line
```

Returns:

* Dynamic line chart of yearly sales (image)

---

## 📊 Features

* ✔ Time series decomposition (trend + seasonality)
* ✔ FFT-based seasonality detection
* ✔ ACF/PACF-based model selection
* ✔ Residual diagnostics
* ✔ Model persistence (no retraining on startup)
* ✔ API-based prediction serving
* ✔ Dynamic visualization endpoint
* ✔ Logging for debugging and traceability

---

## ⚠️ Limitations

* Runs locally using Uvicorn (not deployed)
* No authentication or rate limiting
* Model retraining is manual
* No cloud storage for artifacts

---

## 🔮 Future Improvements

* Deploy on cloud (Render / AWS)
* Add authentication (JWT)
* Add model versioning
* Automate retraining pipeline
* Add dashboard (Streamlit / React)
* Use advanced models (Prophet / LSTM)

---

## 📌 Key Learnings

* Difference between **trend vs seasonality**
* Why **differencing is required**
* How SARIMA models time dependencies
* Importance of **residual diagnostics**
* Converting ML models into **APIs**

---

## 👨‍💻 Author

Shivam
Data Scientist

---

## ⭐ Note

This project demonstrates how to go from:

```
Raw data → Statistical modeling → API → Production-style system
```

---
