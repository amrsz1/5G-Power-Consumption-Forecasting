# src/config.py — Unified Forecast Task Configuration

SAMPLING_FREQ = "1h"       # Data sampling interval
INPUT_WINDOW = 48          # Lookback window in hours (48 time steps)
FORECAST_HORIZON = 24      # Prediction horizon in hours (24 time steps)
STRIDE = 1                 # Sliding window step size in hours

TARGET_COL = "Energy"
ENTITY_COL = "BS"
TIME_COL = "Time"

RANDOM_SEED = 42