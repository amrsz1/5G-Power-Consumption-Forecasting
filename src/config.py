# src/config.py — Unified Forecast Task & Data Split Configuration

SAMPLING_FREQ = "1h"       # Data sampling interval
INPUT_WINDOW = 48          # Lookback window in hours (48 time steps)
FORECAST_HORIZON = 24      # Prediction horizon in hours (24 time steps)
STRIDE = 1                 # Sliding window step size in hours

TARGET_COL = "energy_kwh"
ENTITY_COL = "bs_id"
TIME_COL = "timestamp"

RANDOM_SEED = 42

# -------------------------------------------------------------------------
# TASK 4.1 & 4.2: Chronological & Station Split Configuration
# -------------------------------------------------------------------------
SEEN_STATION_RATIO = 0.80  # 80% stations for Train/Val/Test, 20% Unseen for generalization

# Chronological split ratios (applied strictly ordered by timestamp, no shuffling)
TRAIN_TIME_RATIO = 0.70    # First 70% of timeline -> Train
VAL_TIME_RATIO = 0.15      # Next 15% of timeline  -> Validation
TEST_TIME_RATIO = 0.15     # Final 15% of timeline -> In-Distribution Temporal Test

# Optional explicit boundary dates (set to ISO strings e.g. "2023-01-06 00:00:00" to override ratios)
TRAIN_END_DATE = None
VAL_END_DATE = None