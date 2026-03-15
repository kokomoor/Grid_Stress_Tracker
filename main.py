"""
main.py — Entry point for the Grid Stress Event Prediction project.

Predicting Power Grid Stress Events Using Weather and Electricity Demand Data
=============================================================================

This script orchestrates the full machine learning pipeline:

  1. DATA ACQUISITION
     - PJM East hourly electricity demand (Kaggle, 2002–2018)
     - Historical weather data: temperature & humidity (Open-Meteo archive API)

  2. PREPROCESSING & FEATURE ENGINEERING
     - Merge demand and weather on hourly timestamps
     - Engineer cyclical calendar features (hour, day-of-week, month)
     - Label grid stress events (demand > 95th percentile)
     - Z-score normalize using training-set statistics

  3. MODEL TRAINING
     - Hybrid neural network with two branches:
       * RNN branch (GRU): encodes 24-hour demand history
       * FC branch (MLP): processes weather + calendar features
     - Branches are fused and passed through dense layers -> P(stress)
     - Trained with class-weighted BCEWithLogitsLoss
     - Early stopping on validation loss

  4. EVALUATION & VISUALIZATION
     - Threshold tuning on validation set (maximize F1)
     - Test-set metrics: Precision, Recall, F1, ROC-AUC
     - Plots: loss curves, ROC, PR curve, confusion matrix, etc.

Usage:
    cd HODL_Project
    source env/bin/activate
    python main.py
"""

import os
import sys
import random
import numpy as np
import torch

import config
from data_utils import merge_and_preprocess, create_dataloaders
from model import HybridGridStressModel
from train_eval import train_model, find_optimal_threshold, evaluate_model
from visualize import generate_all_plots


def set_seed(seed: int = config.SEED):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic behavior (may reduce performance slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select the best available compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def main():
    print("=" * 70)
    print("  GRID STRESS EVENT PREDICTION")
    print("  Hybrid RNN + FC Neural Network")
    print("=" * 70)

    # ── Setup ──────────────────────────────────────────────────────────────
    set_seed()
    device = get_device()
    print(f"\n[Setup] Device: {device}")
    print(f"[Setup] Seed:   {config.SEED}")

    # ── Step 1: Data Acquisition & Preprocessing ──────────────────────────
    print("\n" + "─" * 50)
    print("  STEP 1: Data Acquisition & Preprocessing")
    print("─" * 50)
    df = merge_and_preprocess()
    print(f"\n[Data] Final dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"[Data] Date range: {df['datetime'].min()} → {df['datetime'].max()}")

    # ── Step 2: Create DataLoaders ────────────────────────────────────────
    print("\n" + "─" * 50)
    print("  STEP 2: Train/Val/Test Split & DataLoaders")
    print("─" * 50)
    train_loader, val_loader, test_loader, norm_stats, threshold_mw = \
        create_dataloaders(df)
    print(f"\n[Data] Stress threshold: {threshold_mw:.0f} MW "
          f"({config.STRESS_PERCENTILE}th percentile)")
    print(f"[Data] Normalization stats (from training set):")
    for feat, (mean, std) in norm_stats.items():
        print(f"  {feat:>25s}: mean={mean:.2f}, std={std:.2f}")

    # ── Step 3: Build Model ───────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("  STEP 3: Model Architecture")
    print("─" * 50)
    model = HybridGridStressModel()
    print(model)
    print(f"\nTotal trainable parameters: {model.count_parameters():,}")

    # ── Step 4: Train ─────────────────────────────────────────────────────
    print("\n" + "─" * 50)
    print("  STEP 4: Training")
    print("─" * 50)
    history = train_model(model, train_loader, val_loader, device)

    # ── Step 5: Find Optimal Threshold on Validation Set ──────────────────
    print("\n" + "─" * 50)
    print("  STEP 5: Threshold Tuning")
    print("─" * 50)
    optimal_threshold = find_optimal_threshold(model, val_loader, device)

    # ── Step 6: Evaluate on Test Set ──────────────────────────────────────
    print("\n" + "─" * 50)
    print("  STEP 6: Test Set Evaluation")
    print("─" * 50)
    results = evaluate_model(model, test_loader, device, threshold=optimal_threshold)

    # ── Step 7: Generate Visualizations ───────────────────────────────────
    print("\n" + "─" * 50)
    print("  STEP 7: Visualization")
    print("─" * 50)
    generate_all_plots(history, results, df_raw=df)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE")
    print("=" * 70)
    print(f"\n  Model saved to:   {config.MODEL_DIR}/best_model.pt")
    print(f"  Results saved to: {config.RESULTS_DIR}/")
    print(f"\n  Key Test Metrics:")
    print(f"    Precision:  {results['precision']:.4f}")
    print(f"    Recall:     {results['recall']:.4f}")
    print(f"    F1 Score:   {results['f1']:.4f}")
    print(f"    ROC AUC:    {results['roc_auc']:.4f}")
    print()

    return results


if __name__ == "__main__":
    main()
