"""
Forecasting Models:
1. SARIMA
2. Facebook Prophet
3. XGBoost with lag features
4. LSTM (deep learning)
"""

import numpy as np
import pandas as pd
import warnings
import pickle
import os
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
def rmse(y_true, y_pred):
    return np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2))

def mae(y_true, y_pred):
    return np.mean(np.abs(np.array(y_true) - np.array(y_pred)))

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


# ─────────────────────────────────────────────
# 1. SARIMA
# ─────────────────────────────────────────────
def train_sarima(train_series: pd.Series, forecast_steps: int = 8):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    try:
        model = SARIMAX(
            train_series,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 0, 52),
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        result = model.fit(disp=False, maxiter=100)
        forecast = result.forecast(steps=forecast_steps)
        return forecast.values, result
    except Exception as e:
        # Fallback to simple ARIMA if SARIMA fails
        from statsmodels.tsa.arima.model import ARIMA
        model = ARIMA(train_series, order=(1, 1, 1))
        result = model.fit()
        forecast = result.forecast(steps=forecast_steps)
        return forecast.values, result


# ─────────────────────────────────────────────
# 2. Prophet
# ─────────────────────────────────────────────
def train_prophet(train_df: pd.DataFrame, forecast_steps: int = 8):
    from prophet import Prophet
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode='multiplicative',
        changepoint_prior_scale=0.05
    )
    m.fit(train_df[['ds', 'y']])
    future = m.make_future_dataframe(periods=forecast_steps, freq='W')
    forecast = m.predict(future)
    preds = forecast.tail(forecast_steps)['yhat'].values
    return preds, m


# ─────────────────────────────────────────────
# 3. XGBoost with lag features
# ─────────────────────────────────────────────
FEATURE_COLS = [
    'lag_1', 'lag_4', 'lag_13', 'lag_26',
    'rolling_mean_4', 'rolling_mean_8', 'rolling_mean_13',
    'rolling_std_4', 'rolling_std_13',
    'week_of_year', 'month', 'quarter', 'year', 'trend'
]

def train_xgboost(train_df: pd.DataFrame, val_df: pd.DataFrame = None):
    from xgboost import XGBRegressor

    train_clean = train_df.dropna(subset=FEATURE_COLS + ['y'])
    X_train = train_clean[FEATURE_COLS]
    y_train = train_clean['y']

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0
    )
    model.fit(X_train, y_train)
    return model

def predict_xgboost(model, train_df: pd.DataFrame, forecast_steps: int = 8):
    """Recursive multi-step forecasting for XGBoost."""
    history = train_df.copy().sort_values('ds').reset_index(drop=True)
    preds = []

    last_ds = history['ds'].iloc[-1]
    last_trend = history['trend'].iloc[-1]

    for step in range(forecast_steps):
        next_ds = last_ds + pd.Timedelta(weeks=step+1)
        row = {}

        # Lag features from history + already predicted values
        all_y = list(history['y'].values) + preds
        n = len(all_y)
        row['lag_1']  = all_y[-1]  if n >= 1  else 0
        row['lag_4']  = all_y[-4]  if n >= 4  else 0
        row['lag_13'] = all_y[-13] if n >= 13 else 0
        row['lag_26'] = all_y[-26] if n >= 26 else 0

        row['rolling_mean_4']  = np.mean(all_y[-4:])  if n >= 4  else np.mean(all_y)
        row['rolling_mean_8']  = np.mean(all_y[-8:])  if n >= 8  else np.mean(all_y)
        row['rolling_mean_13'] = np.mean(all_y[-13:]) if n >= 13 else np.mean(all_y)
        row['rolling_std_4']   = np.std(all_y[-4:])   if n >= 4  else 0
        row['rolling_std_13']  = np.std(all_y[-13:])  if n >= 13 else 0

        row['week_of_year'] = next_ds.isocalendar()[1]
        row['month']        = next_ds.month
        row['quarter']      = (next_ds.month - 1) // 3 + 1
        row['year']         = next_ds.year
        row['trend']        = last_trend + step + 1

        X = pd.DataFrame([row])[FEATURE_COLS]
        pred = model.predict(X)[0]
        preds.append(max(pred, 0))  # Sales can't be negative

    return np.array(preds)


# ─────────────────────────────────────────────
# 4. LSTM
# ─────────────────────────────────────────────
def train_lstm(train_series: np.ndarray, forecast_steps: int = 8, lookback: int = 13):
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(train_series.reshape(-1, 1))

    # Create sequences
    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i-lookback:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(patience=10, restore_best_weights=True, verbose=0)

    model.fit(X, y, epochs=100, batch_size=16, validation_split=0.1,
              callbacks=[es], verbose=0)

    # Recursive forecast
    preds_scaled = []
    current_seq = scaled[-lookback:].reshape(1, lookback, 1)

    for _ in range(forecast_steps):
        next_val = model.predict(current_seq, verbose=0)[0, 0]
        preds_scaled.append(next_val)
        current_seq = np.append(current_seq[:, 1:, :],
                                [[[next_val]]], axis=1)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    preds = np.maximum(preds, 0)
    return preds, model, scaler


# ─────────────────────────────────────────────
# Model comparison & auto selection
# ─────────────────────────────────────────────
def evaluate_all_models(train_df, val_df, forecast_steps=8):
    """Train all models on train, evaluate on val, return best model name + all results."""
    results = {}
    y_val = val_df['y'].values

    print("  Training SARIMA...", end=' ')
    try:
        sarima_preds, sarima_model = train_sarima(train_df.set_index('ds')['y'], forecast_steps)
        results['SARIMA'] = {
            'preds': sarima_preds,
            'rmse': rmse(y_val, sarima_preds),
            'mae': mae(y_val, sarima_preds),
            'mape': mape(y_val, sarima_preds),
            'model': sarima_model
        }
        print(f"RMSE={results['SARIMA']['rmse']:,.0f}")
    except Exception as e:
        print(f"Failed: {e}")

    print("  Training Prophet...", end=' ')
    try:
        prophet_preds, prophet_model = train_prophet(train_df, forecast_steps)
        results['Prophet'] = {
            'preds': prophet_preds,
            'rmse': rmse(y_val, prophet_preds),
            'mae': mae(y_val, prophet_preds),
            'mape': mape(y_val, prophet_preds),
            'model': prophet_model
        }
        print(f"RMSE={results['Prophet']['rmse']:,.0f}")
    except Exception as e:
        print(f"Failed: {e}")

    print("  Training XGBoost...", end=' ')
    try:
        xgb_model = train_xgboost(train_df)
        xgb_preds = predict_xgboost(xgb_model, train_df, forecast_steps)
        results['XGBoost'] = {
            'preds': xgb_preds,
            'rmse': rmse(y_val, xgb_preds),
            'mae': mae(y_val, xgb_preds),
            'mape': mape(y_val, xgb_preds),
            'model': xgb_model
        }
        print(f"RMSE={results['XGBoost']['rmse']:,.0f}")
    except Exception as e:
        print(f"Failed: {e}")

    print("  Training LSTM...", end=' ')
    try:
        lstm_preds, lstm_model, lstm_scaler = train_lstm(
            train_df['y'].values, forecast_steps)
        results['LSTM'] = {
            'preds': lstm_preds,
            'rmse': rmse(y_val, lstm_preds),
            'mae': mae(y_val, lstm_preds),
            'mape': mape(y_val, lstm_preds),
            'model': (lstm_model, lstm_scaler)
        }
        print(f"RMSE={results['LSTM']['rmse']:,.0f}")
    except Exception as e:
        print(f"Failed: {e}")

    # Auto-select best by RMSE
    best_model = min(results, key=lambda k: results[k]['rmse'])
    return results, best_model


if __name__ == '__main__':
    from data_preprocessing import load_and_clean_data, engineer_features, train_val_split
    import os; os.chdir('')

    df = load_and_clean_data('outputs/sales_data.csv')
    df = engineer_features(df)

    # Test on one state
    state_df = df[df['State'] == 'California'].sort_values('ds').reset_index(drop=True)
    train, val = train_val_split(state_df, val_weeks=8)
    print(f"\nCalifornia — Train: {len(train)} weeks, Val: {len(val)} weeks")
    results, best = evaluate_all_models(train, val, forecast_steps=8)
    print(f"\nBest model: {best} (RMSE={results[best]['rmse']:,.0f})")
