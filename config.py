"""
config.py — Central configuration for the Grid Stress Event Prediction project.

Defines all hyperparameters, file paths, feature lists, and constants used
across the data pipeline, model definition, training, and evaluation modules.
"""

import os

# =============================================================================
# Paths
# =============================================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
MODEL_DIR = os.path.join(PROJECT_DIR, "saved_models")

# Raw data subdirectory (for downloaded CSVs)
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# Ensure directories exist
for d in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)

# =============================================================================
# Dataset Configuration
# =============================================================================

# PJM region to use — PJME (PJM East) has the longest continuous record
PJM_REGION = "PJME"

# Representative weather station location for PJM East region
# Philadelphia, PA — central to the PJM East territory
WEATHER_LATITUDE = 39.95
WEATHER_LONGITUDE = -75.16

# =============================================================================
# Grid Stress Threshold
# =============================================================================

# An hour is labeled as a "grid stress event" if demand exceeds this percentile
STRESS_PERCENTILE = 95

# =============================================================================
# Feature Engineering
# =============================================================================

# Number of past hourly load values fed into the RNN branch
SEQUENCE_LENGTH = 24  # 24 hours of recent demand history

# Calendar / temporal features extracted from the timestamp
CALENDAR_FEATURES = [
    "hour_sin", "hour_cos",       # cyclical encoding of hour-of-day
    "dow_sin", "dow_cos",         # cyclical encoding of day-of-week
    "month_sin", "month_cos",     # cyclical encoding of month (seasonality)
    "is_weekend",                 # binary flag for Saturday/Sunday
]

# Weather features merged from NOAA / Open-Meteo data
WEATHER_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
]

# Combined static (tabular) features for the FC branch
TABULAR_FEATURES = CALENDAR_FEATURES + WEATHER_FEATURES

# =============================================================================
# Train / Validation / Test Split
# =============================================================================

# Chronological splits — avoids data leakage in time series
TRAIN_FRAC = 0.70   # first 70% of data for training
VAL_FRAC = 0.15     # next 15% for validation / early stopping
TEST_FRAC = 0.15    # final 15% for held-out evaluation

# =============================================================================
# Model Architecture Hyperparameters
# =============================================================================

# --- RNN Branch (processes recent load sequence) ---
RNN_INPUT_SIZE = 1          # univariate: just the MW demand value per timestep
RNN_HIDDEN_SIZE = 64        # GRU hidden state dimensionality
RNN_NUM_LAYERS = 2          # stacked GRU layers
RNN_DROPOUT = 0.2           # dropout between GRU layers

# --- FC Branch (processes weather + calendar features) ---
FC_HIDDEN_SIZES = [64, 32]  # fully-connected layer widths
FC_DROPOUT = 0.3            # dropout between FC layers

# --- Fusion Head (merges both branches) ---
FUSION_HIDDEN_SIZES = [64, 32]  # dense layers after concatenation
FUSION_DROPOUT = 0.3

# =============================================================================
# Training Hyperparameters
# =============================================================================

BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5         # L2 regularization
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 7  # stop if val loss doesn't improve for N epochs

# Class weighting: stress events are rare, so we up-weight the positive class.
# If set to None, weights are computed automatically from class frequencies.
POS_WEIGHT = None

# Random seed for reproducibility
SEED = 42
