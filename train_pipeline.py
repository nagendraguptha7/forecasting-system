"""
Main Training Pipeline
Trains all models for all states, selects best, saves forecasts.
"""

import sys, os
sys.path.insert(0, '')
sys.path.insert(0, 'models')

import pandas as pd
import numpy as np
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import load_and_clean_data, engineer_features, train_val_split
from forecasting_models import evaluate_all_models, predict_xgboost, train_sarima, train_prophet, train_lstm, FEATURE_COLS


def run_full_pipeline(data_path: str, output_dir: str, forecast_steps: int = 8):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("LOADING & PREPROCESSING DATA")
    print("=" * 60)
    df=pd.read_csv("outputs/processed_data.csv",parse_dates=["ds"])
    df.to_csv(f"{output_dir}/processed_data.csv", index=False)
    print(f"States: {df['State'].nunique()} | Weeks: {df['ds'].nunique()}")

    all_forecasts = []
    model_selection = {}
    all_metrics = []

    states = sorted(df['State'].unique())
    print(f"\n{'=' * 60}")
    print(f"TRAINING MODELS FOR {len(states)} STATES")
    print(f"{'=' * 60}")

    for i, state in enumerate(states, 1):
        print(f"\n[{i}/{len(states)}] {state}")
        state_df = df[df['State'] == state].sort_values('ds').reset_index(drop=True)
        train, val = train_val_split(state_df, val_weeks=forecast_steps)

        if len(train) < 30:
            print(f"  Skipping — not enough data ({len(train)} weeks)")
            continue

        results, best_model_name = evaluate_all_models(train, val, forecast_steps)
        model_selection[state] = best_model_name

        # Record metrics
        for model_name, res in results.items():
            all_metrics.append({
                'State': state,
                'Model': model_name,
                'RMSE': round(res['rmse'], 2),
                'MAE': round(res['mae'], 2),
                'MAPE': round(res['mape'], 2),
                'Best': model_name == best_model_name
            })

        print(f"  ✓ Best model: {best_model_name}")

        # Re-train best model on full data (train+val) for final forecast
        full_data = state_df.copy()
        last_date = full_data['ds'].max()
        forecast_dates = [last_date + pd.Timedelta(weeks=w) for w in range(1, forecast_steps+1)]

        try:
            if best_model_name == 'SARIMA':
                final_preds, _ = train_sarima(full_data.set_index('ds')['y'], forecast_steps)
            elif best_model_name == 'Prophet':
                final_preds, _ = train_prophet(full_data, forecast_steps)
            elif best_model_name == 'XGBoost':
                from forecasting_models import train_xgboost
                xgb_m = train_xgboost(full_data)
                final_preds = predict_xgboost(xgb_m, full_data, forecast_steps)
            elif best_model_name == 'LSTM':
                from forecasting_models import train_lstm
                final_preds, _, _ = train_lstm(full_data['y'].values, forecast_steps)
            else:
                final_preds = results[best_model_name]['preds']
        except Exception as e:
            print(f"  Warning: Re-train failed ({e}), using val preds")
            final_preds = results[best_model_name]['preds']

        for date, pred in zip(forecast_dates, final_preds):
            all_forecasts.append({
                'State': state,
                'Forecast_Date': date.strftime('%Y-%m-%d'),
                'Forecast_Week': forecast_dates.index(date) + 1,
                'Predicted_Sales': round(max(float(pred), 0), 2),
                'Best_Model': best_model_name
            })

    # Save outputs
    forecasts_df = pd.DataFrame(all_forecasts)
    forecasts_df.to_csv(f"{output_dir}/forecasts_8weeks.csv", index=False)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(f"{output_dir}/model_metrics.csv", index=False)

    with open(f"{output_dir}/model_selection.json", 'w') as f:
        json.dump(model_selection, f, indent=2)

    print(f"\n{'=' * 60}")
    print("PIPELINE COMPLETE")
    print(f"{'=' * 60}")
    print(f"Forecasts saved: {output_dir}/forecasts_8weeks.csv")
    print(f"Metrics saved:   {output_dir}/model_metrics.csv")
    print(f"\nModel selection summary:")
    from collections import Counter
    counts = Counter(model_selection.values())
    for model, count in counts.most_common():
        print(f"  {model}: {count} states")

    return forecasts_df, metrics_df, model_selection


if __name__ == '__main__':
    forecasts, metrics, selection = run_full_pipeline(
        data_path='outputs/sales_data.csv',
        output_dir='outputs',
        forecast_steps=8
    )
    print("\nSample forecast:")
    print(forecasts[forecasts['State'] == 'California'].to_string(index=False))
