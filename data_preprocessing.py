"""
Data Preprocessing & Feature Engineering
Time Series Forecasting - Sales by State
"""

import pandas as pd
import numpy as np
from datetime import timedelta
import warnings
warnings.filterwarnings('ignore')


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Load CSV, clean, resample to weekly frequency per state."""
    df = pd.read_csv(filepath, parse_dates=['Date'])
    df = df[['State', 'Date', 'Sales']].copy()
    df = df.dropna(subset=['Date', 'Sales'])
    df['Sales'] = pd.to_numeric(df['Sales'], errors='coerce').fillna(0)

    # Resample each state to weekly (Sunday-ending weeks) to get consistent frequency
    resampled = []
    for state, group in df.groupby('State'):
        group = group.set_index('Date').sort_index()
        weekly = group['Sales'].resample('W').sum().reset_index()
        weekly['State'] = state
        resampled.append(weekly)

    df_weekly = pd.concat(resampled, ignore_index=True)
    df_weekly = df_weekly.rename(columns={'Date': 'ds', 'Sales': 'y'})

    # Forward fill any missing weeks
    all_states = df_weekly['State'].unique()
    full_range = pd.date_range(df_weekly['ds'].min(), df_weekly['ds'].max(), freq='W')
    filled = []
    for state in all_states:
        state_df = df_weekly[df_weekly['State'] == state].set_index('ds')
        state_df = state_df.reindex(full_range).ffill().bfill()
        state_df['State'] = state
        state_df = state_df.reset_index().rename(columns={'index': 'ds'})
        filled.append(state_df)

    df_clean = pd.concat(filled, ignore_index=True)
    return df_clean


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lag features, rolling stats, calendar features."""
    df = df.sort_values(['State', 'ds']).copy()
    result = []

    for state, group in df.groupby('State'):
        g = group.copy().reset_index(drop=True)

        # Lag features
        g['lag_1']  = g['y'].shift(1)   # 1 week ago
        g['lag_4']  = g['y'].shift(4)   # ~1 month ago
        g['lag_13'] = g['y'].shift(13)  # ~3 months ago (quarterly)
        g['lag_26'] = g['y'].shift(26)  # ~6 months ago
        g['lag_52'] = g['y'].shift(52)  # 1 year ago

        # Rolling statistics
        g['rolling_mean_4']  = g['y'].shift(1).rolling(4).mean()
        g['rolling_mean_8']  = g['y'].shift(1).rolling(8).mean()
        g['rolling_mean_13'] = g['y'].shift(1).rolling(13).mean()
        g['rolling_std_4']   = g['y'].shift(1).rolling(4).std()
        g['rolling_std_13']  = g['y'].shift(1).rolling(13).std()

        # Calendar features
        g['week_of_year'] = g['ds'].dt.isocalendar().week.astype(int)
        g['month']        = g['ds'].dt.month
        g['quarter']      = g['ds'].dt.quarter
        g['year']         = g['ds'].dt.year

        # Holiday flag (major US federal holidays - week containing them)
        holiday_months_weeks = {
            (1, 1): 1,   # New Year
            (7, 4): 27,  # Independence Day
            (11, 4): 47, # Thanksgiving (approx week 47)
            (12, 25): 52 # Christmas
        }
        g['is_holiday_week'] = g['month'].isin([1, 7, 11, 12]).astype(int)

        # Trend feature (time index)
        g['trend'] = np.arange(len(g))

        result.append(g)

    return pd.concat(result, ignore_index=True)


def train_val_split(state_df: pd.DataFrame, val_weeks: int = 8):
    """Time-aware split — no data leakage."""
    state_df = state_df.sort_values('ds').reset_index(drop=True)
    split_idx = len(state_df) - val_weeks
    train = state_df.iloc[:split_idx].copy()
    val   = state_df.iloc[split_idx:].copy()
    return train, val


if __name__ == '__main__':
    df = load_and_clean_data('outputs/sales_data.csv')
    df = engineer_features(df)
    print(f"Shape: {df.shape}")
    print(f"States: {df['State'].nunique()}")
    print(f"Date range: {df['ds'].min()} → {df['ds'].max()}")
    print(f"Columns: {list(df.columns)}")
    df.to_csv('processed_data.csv', index=False)
    print("Saved processed_data.csv")
