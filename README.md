# 📈 End-to-End Time Series Forecasting System

## Overview
Production-ready sales forecasting system that trains 4 ML models per state, auto-selects the best performer, and serves predictions via a REST API.

**Dataset:** Weekly beverage sales per US state (2019–2023)  
**Goal:** Forecast next 8 weeks of sales per state  

---

## Project Structure

```
forecasting_project/
├── data_preprocessing.py      # Data loading, cleaning, feature engineering
├── train_pipeline.py          # Full training orchestration for all states
├── models/
│   └── forecasting_models.py  # SARIMA, Prophet, XGBoost, LSTM implementations
├── api/
│   └── app.py                 # Flask REST API
├── outputs/
│   ├── forecasts_8weeks.csv   # Final predictions
│   ├── model_metrics.csv      # RMSE/MAE/MAPE per model per state
│   └── model_selection.json   # Best model per state
└── README.md
```

---

## Models Implemented

| Model | Approach | Seasonality Handling |
|-------|----------|----------------------|
| SARIMA | Statistical, SARIMAX(1,1,1)(1,1,0,52) | Yes — seasonal order 52 weeks |
| Facebook Prophet | Bayesian additive, multiplicative mode | Yes — yearly seasonality |
| XGBoost | Gradient boosting + lag features | Implicit via lag/rolling features |
| LSTM | Deep learning, 2-layer with Dropout | Implicit via lookback window (13 weeks) |

---

## Feature Engineering

All features are built **without data leakage** — lag values are shifted before rolling stats.

| Feature | Description |
|---------|-------------|
| `lag_1` | Sales 1 week ago |
| `lag_4` | Sales ~1 month ago |
| `lag_13` | Sales ~1 quarter ago |
| `lag_26` | Sales ~6 months ago |
| `rolling_mean_4/8/13` | Rolling averages (4, 8, 13 weeks) |
| `rolling_std_4/13` | Rolling standard deviation |
| `week_of_year` | ISO week number (1–52) |
| `month` | Month number |
| `quarter` | Quarter (1–4) |
| `year` | Year |
| `is_holiday_week` | Flag for major US holiday months |
| `trend` | Linear time index |

**Train/Val Split:** Last 8 weeks held out as validation — no shuffle, strict time ordering to prevent leakage.

---

## Model Selection

For each state, all 4 models are trained and evaluated on the 8-week validation set. The model with the lowest **RMSE** is selected and re-trained on the full dataset for the final forecast.

**Observed results (5-state demo):**

| State | Best Model | RMSE |
|-------|-----------|------|
| California | XGBoost | ~579M |
| Texas | XGBoost | ~615M |
| Florida | LSTM | ~503M |
| New York | XGBoost | ~290M |
| Georgia | LSTM | ~253M |

XGBoost and LSTM consistently outperform SARIMA and Prophet on this dataset — likely because the data has irregular frequencies that benefit from feature-based approaches over traditional time series models.

---

## API Endpoints

Start the API:
```bash
cd forecasting_project/api
python app.py
```

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/states` | List all states |
| GET | `/forecast/<state>` | 8-week forecast for a state |
| GET | `/forecast/<state>?weeks=4` | N-week forecast (1–8) |
| GET | `/forecast/all` | All states forecast |
| GET | `/metrics/<state>` | Model comparison for a state |
| GET | `/metrics/summary` | Aggregated metrics across all states |
| GET | `/models/selection` | Best model per state |

### Example Responses

**GET /forecast/California**
```json
{
  "state": "California",
  "best_model": "XGBoost",
  "weeks_forecasted": 8,
  "forecasts": [
    {"Forecast_Date": "2023-12-10", "Forecast_Week": 1, "Predicted_Sales": 847293120.5},
    {"Forecast_Date": "2023-12-17", "Forecast_Week": 2, "Predicted_Sales": 863941027.0},
    ...
  ]
}
```

**GET /metrics/California**
```json
{
  "state": "California",
  "best_model": "XGBoost",
  "model_comparison": [
    {"Model": "SARIMA",  "RMSE": 894872615, "MAE": 748291033, "MAPE": 14.2, "Best": false},
    {"Model": "Prophet", "RMSE": 652165728, "MAE": 531849021, "MAPE": 9.8,  "Best": false},
    {"Model": "XGBoost", "RMSE": 579069512, "MAE": 471382940, "MAPE": 8.1,  "Best": true},
    {"Model": "LSTM",    "RMSE": 581324383, "MAE": 474019283, "MAPE": 8.3,  "Best": false}
  ]
}
```

---

## How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn xgboost prophet tensorflow statsmodels flask openpyxl python-dateutil
```

### 2. Run training pipeline
```bash
python train_pipeline.py
```
This will:
- Load and clean the sales data
- Resample to weekly frequency
- Engineer all features
- Train all 4 models per state
- Auto-select best model by RMSE
- Save forecasts and metrics to `outputs/`

### 3. Start the API
```bash
cd api && python app.py
```

### 4. Query a forecast
```bash
curl http://localhost:5000/forecast/California
curl http://localhost:5000/metrics/summary
curl http://localhost:5000/models/selection
```

---

## Design Decisions

- **Weekly resampling:** Raw data has irregular dates; resampling to weekly ensures consistent frequency required by SARIMA/LSTM
- **Multiplicative Prophet:** Sales data shows proportional seasonal swings (higher variance in high-sales periods), so multiplicative mode fits better than additive
- **Recursive XGBoost forecasting:** For multi-step ahead prediction, each forecast step feeds back as input for the next — this mimics ARIMA's multi-step behavior
- **LSTM lookback = 13 weeks:** One quarter of history gives the model enough seasonal context without overfitting on small datasets
- **Production API design:** Forecasts are pre-computed and cached in CSV — the API serves from disk rather than running models on each request, making it fast and stateless

---

*Built with Python, scikit-learn, XGBoost, Prophet, TensorFlow/Keras, statsmodels, Flask*
