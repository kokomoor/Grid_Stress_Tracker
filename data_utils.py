"""
data_utils.py — Data downloading, preprocessing, feature engineering, and
PyTorch Dataset/DataLoader creation for the Grid Stress Prediction project.

Pipeline overview:
  1. Download PJM hourly energy data (Kaggle) and weather data (Open-Meteo).
  2. Merge on datetime, forward-fill small gaps, drop remaining NaNs.
  3. Engineer cyclical calendar features and binary stress labels.
  4. Normalize continuous features (z-score using training-set statistics).
  5. Build sliding-window samples: each sample pairs a fixed-length window
     of recent demand (for the RNN) with the current hour's tabular features
     (for the FC branch) and the binary stress label.
  6. Wrap in PyTorch Datasets and DataLoaders with chronological splits.
"""

import os
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

import config


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data Downloading
# ─────────────────────────────────────────────────────────────────────────────

def download_pjm_data() -> pd.DataFrame:
    """
    Download the PJM Hourly Energy Consumption dataset from Kaggle via
    kagglehub.  Returns a DataFrame with columns ['Datetime', '<REGION>_MW'].
    """
    csv_path = os.path.join(config.RAW_DATA_DIR, f"{config.PJM_REGION}_hourly.csv")

    if os.path.exists(csv_path):
        print(f"[PJM] Loading cached data from {csv_path}")
        return pd.read_csv(csv_path)

    print("[PJM] Downloading PJM Hourly Energy Consumption dataset from Kaggle...")
    import kagglehub
    dataset_dir = kagglehub.dataset_download("robikscube/hourly-energy-consumption")
    src = os.path.join(dataset_dir, f"{config.PJM_REGION}_hourly.csv")

    # Copy to our raw data directory for reproducibility
    import shutil
    shutil.copy2(src, csv_path)
    print(f"[PJM] Saved to {csv_path}")
    return pd.read_csv(csv_path)


def download_weather_data(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Download hourly historical weather data (temperature, humidity) from
    Open-Meteo's free archive API for the configured lat/lon.

    The API limits queries to roughly 1-year chunks, so we loop over annual
    intervals and concatenate.  Results are cached to CSV.

    Parameters
    ----------
    start_date : str  — "YYYY-MM-DD"
    end_date   : str  — "YYYY-MM-DD"

    Returns
    -------
    DataFrame with columns ['date', 'temperature_2m', 'relative_humidity_2m']
    where 'date' is a datetime64.
    """
    csv_path = os.path.join(config.RAW_DATA_DIR, "weather_hourly.csv")

    if os.path.exists(csv_path):
        print(f"[Weather] Loading cached data from {csv_path}")
        df = pd.read_csv(csv_path, parse_dates=["date"])
        return df

    print("[Weather] Downloading hourly weather data from Open-Meteo archive API...")
    import openmeteo_requests

    om = openmeteo_requests.Client()
    url = "https://archive-api.open-meteo.com/v1/archive"

    # Split into yearly chunks to respect API limits
    all_frames = []
    current_start = pd.Timestamp(start_date)
    final_end = pd.Timestamp(end_date)

    while current_start < final_end:
        chunk_end = min(current_start + pd.DateOffset(months=6) - pd.Timedelta(days=1),
                        final_end)
        params = {
            "latitude": config.WEATHER_LATITUDE,
            "longitude": config.WEATHER_LONGITUDE,
            "start_date": current_start.strftime("%Y-%m-%d"),
            "end_date": chunk_end.strftime("%Y-%m-%d"),
            "hourly": ["temperature_2m", "relative_humidity_2m"],
            "timezone": "America/New_York",
        }
        print(f"  Fetching weather {params['start_date']} → {params['end_date']} ...")
        responses = om.weather_api(url, params=params)
        r = responses[0]

        hourly = r.Hourly()
        timestamps = pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        )
        chunk_df = pd.DataFrame({
            "date": timestamps,
            "temperature_2m": hourly.Variables(0).ValuesAsNumpy(),
            "relative_humidity_2m": hourly.Variables(1).ValuesAsNumpy(),
        })
        all_frames.append(chunk_df)
        current_start = chunk_end + pd.Timedelta(days=1)

        # Polite rate limiting
        time.sleep(0.5)

    weather_df = pd.concat(all_frames, ignore_index=True)

    # Convert UTC-aware timestamps to US/Eastern (PJM operates in Eastern time)
    weather_df["date"] = (
        weather_df["date"]
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
    )
    weather_df.to_csv(csv_path, index=False)
    print(f"[Weather] Saved {len(weather_df)} rows to {csv_path}")
    return weather_df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Merging & Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def merge_and_preprocess() -> pd.DataFrame:
    """
    Load PJM demand and weather data, merge on hourly timestamp, engineer
    features, and label grid stress events.

    Returns a clean DataFrame sorted by time with columns:
      - datetime, demand_MW, temperature_2m, relative_humidity_2m,
        hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos,
        is_weekend, stress_event (0/1)
    """
    processed_path = os.path.join(config.PROCESSED_DATA_DIR, "merged_dataset.csv")
    if os.path.exists(processed_path):
        print(f"[Preprocess] Loading cached merged dataset from {processed_path}")
        df = pd.read_csv(processed_path, parse_dates=["datetime"])
        return df

    # --- Load raw data ---
    pjm_df = download_pjm_data()
    pjm_df.columns = ["datetime", "demand_MW"]
    pjm_df["datetime"] = pd.to_datetime(pjm_df["datetime"])
    pjm_df = pjm_df.sort_values("datetime").reset_index(drop=True)

    start_date = pjm_df["datetime"].min().strftime("%Y-%m-%d")
    end_date = pjm_df["datetime"].max().strftime("%Y-%m-%d")

    weather_df = download_weather_data(start_date, end_date)
    weather_df["date"] = pd.to_datetime(weather_df["date"])

    # --- Merge on nearest hour ---
    # Round both to the hour to align timestamps
    pjm_df["datetime"] = pjm_df["datetime"].dt.floor("h")
    weather_df["date"] = weather_df["date"].dt.floor("h")

    merged = pd.merge(
        pjm_df,
        weather_df,
        left_on="datetime",
        right_on="date",
        how="inner",
    )
    merged = merged.drop(columns=["date"]).sort_values("datetime").reset_index(drop=True)
    print(f"[Preprocess] Merged shape: {merged.shape}")

    # Forward-fill small gaps in weather data (up to 6 hours)
    merged[config.WEATHER_FEATURES] = (
        merged[config.WEATHER_FEATURES].ffill(limit=6)
    )
    # Drop any remaining rows with NaNs
    before = len(merged)
    merged = merged.dropna().reset_index(drop=True)
    print(f"[Preprocess] Dropped {before - len(merged)} rows with NaN values")

    # --- Feature Engineering ---
    dt = merged["datetime"]

    # Cyclical encoding of hour (0-23)
    merged["hour_sin"] = np.sin(2 * np.pi * dt.dt.hour / 24)
    merged["hour_cos"] = np.cos(2 * np.pi * dt.dt.hour / 24)

    # Cyclical encoding of day-of-week (0=Monday, 6=Sunday)
    merged["dow_sin"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7)
    merged["dow_cos"] = np.cos(2 * np.pi * dt.dt.dayofweek / 7)

    # Cyclical encoding of month (1-12)
    merged["month_sin"] = np.sin(2 * np.pi * dt.dt.month / 12)
    merged["month_cos"] = np.cos(2 * np.pi * dt.dt.month / 12)

    # Binary weekend indicator
    merged["is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)

    # --- Label: Grid Stress Event ---
    threshold = merged["demand_MW"].quantile(config.STRESS_PERCENTILE / 100.0)
    merged["stress_event"] = (merged["demand_MW"] >= threshold).astype(int)
    n_pos = merged["stress_event"].sum()
    n_neg = len(merged) - n_pos
    print(f"[Preprocess] Stress threshold ({config.STRESS_PERCENTILE}th pct): "
          f"{threshold:.0f} MW")
    print(f"[Preprocess] Stress events: {n_pos} ({100*n_pos/len(merged):.1f}%) | "
          f"Non-stress: {n_neg} ({100*n_neg/len(merged):.1f}%)")

    merged.to_csv(processed_path, index=False)
    print(f"[Preprocess] Saved merged dataset to {processed_path}")
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# 3. Normalization
# ─────────────────────────────────────────────────────────────────────────────

def compute_normalization_stats(df: pd.DataFrame, train_end_idx: int) -> dict:
    """
    Compute mean and std for continuous features using ONLY the training
    portion of the data (indices 0..train_end_idx-1) to prevent data leakage.

    Returns dict: { feature_name: (mean, std) }
    """
    train_slice = df.iloc[:train_end_idx]
    stats = {}

    # Normalize demand (used in the RNN input)
    stats["demand_MW"] = (
        train_slice["demand_MW"].mean(),
        train_slice["demand_MW"].std(),
    )

    # Normalize weather features
    for feat in config.WEATHER_FEATURES:
        stats[feat] = (train_slice[feat].mean(), train_slice[feat].std())

    return stats


def normalize_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """
    Apply z-score normalization to demand and weather columns in-place.
    Calendar features (sin/cos, is_weekend) are already in [-1, 1] or {0, 1}
    and don't need normalization.
    """
    df = df.copy()
    for col in ["demand_MW"] + config.WEATHER_FEATURES:
        mean, std = stats[col]
        df[col] = (df[col] - mean) / (std + 1e-8)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. PyTorch Dataset with Sliding Windows
# ─────────────────────────────────────────────────────────────────────────────

class GridStressDataset(Dataset):
    """
    PyTorch Dataset that generates (sequence, tabular, label) tuples for the
    hybrid model.

    Each sample consists of:
      - sequence: (SEQUENCE_LENGTH, 1) tensor of recent normalized demand values
                  fed to the RNN branch.
      - tabular:  (num_tabular_features,) tensor of weather + calendar features
                  fed to the FC branch.
      - label:    scalar (0 or 1) indicating grid stress event.

    The window ends at the *current* timestep, so for index i the RNN sees
    demand from timesteps [i - SEQUENCE_LENGTH, ..., i - 1] and the tabular
    features / label come from timestep i.
    """

    def __init__(self, df: pd.DataFrame, seq_len: int = config.SEQUENCE_LENGTH):
        """
        Parameters
        ----------
        df : DataFrame — must already be normalized and sorted by time.
        seq_len : int — how many past hours of demand to feed the RNN.
        """
        self.seq_len = seq_len

        # Extract arrays for fast indexing
        self.demand = df["demand_MW"].values.astype(np.float32)
        self.tabular = df[config.TABULAR_FEATURES].values.astype(np.float32)
        self.labels = df["stress_event"].values.astype(np.float32)

        # Valid indices: we need seq_len past hours before the current timestep
        self.valid_start = seq_len

    def __len__(self):
        return len(self.demand) - self.valid_start

    def __getitem__(self, idx):
        # Shift idx so that valid_start maps to the first usable row
        actual_idx = idx + self.valid_start

        # RNN input: past seq_len demand values → shape (seq_len, 1)
        seq = self.demand[actual_idx - self.seq_len : actual_idx]
        seq = torch.tensor(seq, dtype=torch.float32).unsqueeze(-1)

        # FC input: current timestep's tabular features
        tab = torch.tensor(self.tabular[actual_idx], dtype=torch.float32)

        # Label for the current timestep
        label = torch.tensor(self.labels[actual_idx], dtype=torch.float32)

        return seq, tab, label


# ─────────────────────────────────────────────────────────────────────────────
# 5. Data Splitting & DataLoader Creation
# ─────────────────────────────────────────────────────────────────────────────

def create_dataloaders(df: pd.DataFrame) -> tuple:
    """
    Split the (already time-sorted) DataFrame chronologically, normalize
    using training-set statistics, wrap in Datasets and DataLoaders.

    Returns
    -------
    (train_loader, val_loader, test_loader, norm_stats, threshold_mw)
    """
    n = len(df)
    train_end = int(n * config.TRAIN_FRAC)
    val_end = int(n * (config.TRAIN_FRAC + config.VAL_FRAC))

    print(f"[Split] Train: 0..{train_end-1}  |  Val: {train_end}..{val_end-1}  |  "
          f"Test: {val_end}..{n-1}")

    # Compute normalization stats from training data only
    norm_stats = compute_normalization_stats(df, train_end)

    # Store the raw stress threshold before normalization
    threshold_mw = df["demand_MW"].quantile(config.STRESS_PERCENTILE / 100.0)

    # Normalize the entire DataFrame using training stats
    df_norm = normalize_features(df, norm_stats)

    # Split into train / val / test DataFrames
    train_df = df_norm.iloc[:train_end].reset_index(drop=True)
    val_df = df_norm.iloc[train_end:val_end].reset_index(drop=True)
    test_df = df_norm.iloc[val_end:].reset_index(drop=True)

    # Print class distributions for each split
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        pos = split_df["stress_event"].sum()
        total = len(split_df)
        print(f"  {name}: {total} samples, {int(pos)} stress events "
              f"({100*pos/total:.1f}%)")

    # Create PyTorch Datasets
    train_ds = GridStressDataset(train_df)
    val_ds = GridStressDataset(val_df)
    test_ds = GridStressDataset(test_df)

    # Create DataLoaders
    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.BATCH_SIZE, shuffle=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=config.BATCH_SIZE, shuffle=False
    )

    return train_loader, val_loader, test_loader, norm_stats, threshold_mw
