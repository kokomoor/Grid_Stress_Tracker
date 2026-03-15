"""
visualize.py — Plotting and visualization utilities for the Grid Stress
Prediction project.

Generates publication-quality figures for:
  1. Training & validation loss curves
  2. ROC curve
  3. Precision-Recall curve
  4. Confusion matrix heatmap
  5. Probability distribution for positive vs. negative classes
  6. Sample time-series with predicted stress events highlighted
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve

import config

# Style configuration
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})


def plot_training_history(history: dict, save_dir: str = config.RESULTS_DIR):
    """Plot training and validation loss + validation AUC over epochs."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", markersize=3)
    ax1.plot(epochs, history["val_loss"], "r-o", label="Val Loss", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (BCE)")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Validation AUC
    ax2.plot(epochs, history["val_auc"], "g-o", label="Val ROC-AUC", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("ROC-AUC")
    ax2.set_title("Validation ROC-AUC")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0.5, 1.0])

    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved training history to {path}")


def plot_roc_curve(results: dict, save_dir: str = config.RESULTS_DIR):
    """Plot the ROC curve with AUC score."""
    fpr, tpr, _ = roc_curve(results["labels"], results["probabilities"])
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(fpr, tpr, "b-", linewidth=2,
            label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    path = os.path.join(save_dir, "roc_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved ROC curve to {path}")


def plot_precision_recall_curve(results: dict, save_dir: str = config.RESULTS_DIR):
    """Plot the Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(
        results["labels"], results["probabilities"]
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(recall, precision, "b-", linewidth=2, label="Precision-Recall Curve")

    # Baseline: prevalence of positive class
    prevalence = results["labels"].mean()
    ax.axhline(y=prevalence, color="k", linestyle="--", linewidth=1,
               label=f"Baseline (prevalence = {prevalence:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    path = os.path.join(save_dir, "precision_recall_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved Precision-Recall curve to {path}")


def plot_confusion_matrix(results: dict, save_dir: str = config.RESULTS_DIR):
    """Plot a heatmap of the confusion matrix."""
    cm = results["confusion_matrix"]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Normal", "Stress"],
        yticklabels=["Normal", "Stress"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix (threshold = {results['threshold']:.3f})")

    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved confusion matrix to {path}")


def plot_probability_distribution(results: dict, save_dir: str = config.RESULTS_DIR):
    """
    Plot histogram of predicted probabilities for stress vs. non-stress hours.
    Helps visualize model discrimination ability.
    """
    probs = results["probabilities"]
    labels = results["labels"]
    threshold = results["threshold"]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(probs[labels == 0], bins=50, alpha=0.6, color="steelblue",
            label="Normal Hours", density=True)
    ax.hist(probs[labels == 1], bins=50, alpha=0.6, color="crimson",
            label="Stress Events", density=True)
    ax.axvline(x=threshold, color="black", linestyle="--", linewidth=1.5,
               label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("Predicted Probability of Stress Event")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Predicted Probabilities by True Class")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(save_dir, "probability_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved probability distribution to {path}")


def plot_demand_with_predictions(
    df_raw, results: dict, n_days: int = 14,
    save_dir: str = config.RESULTS_DIR,
):
    """
    Plot a sample window of raw demand time-series with predicted stress
    events highlighted.  Uses the TEST portion of the raw DataFrame.
    """
    n = len(df_raw)
    test_start = int(n * (config.TRAIN_FRAC + config.VAL_FRAC))

    # Align predictions with the test portion (accounting for sequence window offset)
    offset = config.SEQUENCE_LENGTH
    pred_start = test_start + offset
    n_pred = len(results["labels"])
    pred_end = pred_start + n_pred

    # Limit to n_days worth of hourly data
    n_hours = min(n_days * 24, n_pred)
    window = df_raw.iloc[pred_start : pred_start + n_hours]
    preds = results["predictions"][:n_hours]
    labels = results["labels"][:n_hours]

    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(window["datetime"].values, window["demand_MW"].values,
            "b-", linewidth=0.8, label="Demand (MW)", alpha=0.8)

    # Highlight true stress events
    stress_mask_true = labels == 1
    if stress_mask_true.any():
        ax.scatter(
            window["datetime"].values[stress_mask_true],
            window["demand_MW"].values[stress_mask_true],
            color="red", s=20, zorder=5, label="True Stress Event", alpha=0.7,
        )

    # Highlight predicted stress events
    stress_mask_pred = preds == 1
    if stress_mask_pred.any():
        ax.scatter(
            window["datetime"].values[stress_mask_pred],
            window["demand_MW"].values[stress_mask_pred],
            color="orange", s=40, marker="x", zorder=4,
            label="Predicted Stress Event", alpha=0.7,
        )

    ax.set_xlabel("Date")
    ax.set_ylabel("Demand (MW)")
    ax.set_title(f"Electricity Demand with Stress Event Predictions "
                 f"({n_days}-Day Window)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)

    path = os.path.join(save_dir, "demand_with_predictions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Plot] Saved demand+predictions plot to {path}")


def generate_all_plots(history: dict, results: dict, df_raw=None):
    """Convenience function to generate all visualization plots at once."""
    print("\n[Visualize] Generating all plots...")
    plot_training_history(history)
    plot_roc_curve(results)
    plot_precision_recall_curve(results)
    plot_confusion_matrix(results)
    plot_probability_distribution(results)
    if df_raw is not None:
        plot_demand_with_predictions(df_raw, results)
    print(f"[Visualize] All plots saved to {config.RESULTS_DIR}/")
