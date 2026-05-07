"""
REST API for Sales Forecasting
Serves pre-computed forecasts and supports on-demand prediction.

Endpoints:
  GET  /health                          - Health check
  GET  /states                          - List all available states  
  GET  /forecast/<state>                - Get 8-week forecast for a state
  GET  /forecast/<state>?weeks=N        - Get N-week forecast (1-8)
  GET  /forecast/all                    - All states forecast
  GET  /metrics/<state>                 - Model comparison metrics for a state
  GET  /metrics/summary                 - Aggregated metrics across all states
  GET  /models/selection                - Which model won for each state
"""

from flask import Flask, jsonify, request, abort
import pandas as pd
import json
import os

app = Flask(__name__)

# ── Load pre-computed data ────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'outputs')

def load_data():
    forecasts_path = os.path.join(OUTPUT_DIR, 'forecasts_8weeks.csv')
    metrics_path   = os.path.join(OUTPUT_DIR, 'model_metrics.csv')
    selection_path = os.path.join(OUTPUT_DIR, 'model_selection.json')

    if not os.path.exists(forecasts_path):
        raise FileNotFoundError(
            "Forecasts not found. Run train_pipeline.py first."
        )

    forecasts = pd.read_csv(forecasts_path)
    metrics   = pd.read_csv(metrics_path)
    with open(selection_path) as f:
        selection = json.load(f)
    return forecasts, metrics, selection

try:
    FORECASTS, METRICS, SELECTION = load_data()
    DATA_LOADED = True
    print(f"✓ Loaded forecasts for {FORECASTS['State'].nunique()} states")
except Exception as e:
    DATA_LOADED = False
    print(f"⚠ Data not loaded: {e}")
    FORECASTS, METRICS, SELECTION = None, None, {}


# ── Helper ────────────────────────────────────────────────────────
def state_not_found(state):
    return jsonify({
        'error': f"State '{state}' not found.",
        'available_states': sorted(FORECASTS['State'].unique().tolist()) if DATA_LOADED else []
    }), 404

def normalize_state(state_input: str) -> str:
    """Case-insensitive state lookup."""
    if not DATA_LOADED:
        return state_input
    states = FORECASTS['State'].unique()
    for s in states:
        if s.lower() == state_input.lower().replace('-', ' ').replace('_', ' '):
            return s
    return state_input


# ── Routes ────────────────────────────────────────────────────────
@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'data_loaded': DATA_LOADED,
        'states_available': FORECASTS['State'].nunique() if DATA_LOADED else 0
    })


@app.route('/states')
def list_states():
    if not DATA_LOADED:
        return jsonify({'error': 'Data not loaded'}), 503
    states = sorted(FORECASTS['State'].unique().tolist())
    return jsonify({'states': states, 'count': len(states)})


@app.route('/forecast/all')
def forecast_all():
    if not DATA_LOADED:
        return jsonify({'error': 'Data not loaded'}), 503
    weeks = request.args.get('weeks', 8, type=int)
    weeks = max(1, min(8, weeks))
    df = FORECASTS[FORECASTS['Forecast_Week'] <= weeks]
    result = {}
    for state, grp in df.groupby('State'):
        result[state] = {
            'best_model': SELECTION.get(state, 'N/A'),
            'forecasts': grp[['Forecast_Date', 'Forecast_Week', 'Predicted_Sales']].to_dict('records')
        }
    return jsonify({'weeks_requested': weeks, 'data': result})


@app.route('/forecast/<state_name>')
def forecast_state(state_name):
    if not DATA_LOADED:
        return jsonify({'error': 'Data not loaded'}), 503

    state = normalize_state(state_name)
    df = FORECASTS[FORECASTS['State'] == state]
    if df.empty:
        return state_not_found(state_name)

    weeks = request.args.get('weeks', 8, type=int)
    weeks = max(1, min(8, weeks))
    df = df[df['Forecast_Week'] <= weeks]

    return jsonify({
        'state': state,
        'best_model': SELECTION.get(state, 'N/A'),
        'weeks_forecasted': weeks,
        'forecasts': df[['Forecast_Date', 'Forecast_Week', 'Predicted_Sales']].to_dict('records')
    })


@app.route('/metrics/<state_name>')
def metrics_state(state_name):
    if not DATA_LOADED:
        return jsonify({'error': 'Data not loaded'}), 503

    state = normalize_state(state_name)
    df = METRICS[METRICS['State'] == state]
    if df.empty:
        return state_not_found(state_name)

    return jsonify({
        'state': state,
        'best_model': SELECTION.get(state, 'N/A'),
        'model_comparison': df[['Model', 'RMSE', 'MAE', 'MAPE', 'Best']].to_dict('records')
    })


@app.route('/metrics/summary')
def metrics_summary():
    if not DATA_LOADED:
        return jsonify({'error': 'Data not loaded'}), 503

    summary = METRICS.groupby('Model').agg(
        avg_RMSE=('RMSE', 'mean'),
        avg_MAE=('MAE', 'mean'),
        avg_MAPE=('MAPE', 'mean'),
        times_best=('Best', 'sum')
    ).round(2).reset_index()

    return jsonify({
        'summary': summary.to_dict('records'),
        'total_states': FORECASTS['State'].nunique()
    })


@app.route('/models/selection')
def model_selection():
    if not DATA_LOADED:
        return jsonify({'error': 'Data not loaded'}), 503
    from collections import Counter
    counts = Counter(SELECTION.values())
    return jsonify({
        'selection_by_state': SELECTION,
        'model_counts': dict(counts)
    })


# ── Entry point ───────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n🚀 Starting Forecasting API...")
    print("Endpoints:")
    print("  GET /health")
    print("  GET /states")
    print("  GET /forecast/<state>")
    print("  GET /forecast/all")
    print("  GET /metrics/<state>")
    print("  GET /metrics/summary")
    print("  GET /models/selection\n")
    app.run(debug=True, port=5000)
