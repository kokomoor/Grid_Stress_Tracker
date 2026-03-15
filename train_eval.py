"""
train_eval.py — Training loop, early stopping, and evaluation utilities
for the Hybrid Grid Stress Prediction model.

Handles:
  - Training with class-weighted BCEWithLogitsLoss (to handle class imbalance)
  - Validation-based early stopping
  - Comprehensive evaluation metrics: Precision, Recall, F1, ROC-AUC
  - Threshold-tuned classification using the validation set
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix, precision_recall_curve,
)

import config
from model import HybridGridStressModel


# ─────────────────────────────────────────────────────────────────────────────
# Training Utilities
# ─────────────────────────────────────────────────────────────────────────────

def compute_pos_weight(train_loader: DataLoader) -> torch.Tensor:
    """
    Compute the positive class weight for BCEWithLogitsLoss based on
    class frequency in the training set.

    pos_weight = num_negative / num_positive

    This ensures the loss function gives proportionally more importance to
    the minority class (stress events).
    """
    total_pos = 0
    total_samples = 0
    for _, _, labels in train_loader:
        total_pos += labels.sum().item()
        total_samples += len(labels)

    total_neg = total_samples - total_pos
    weight = total_neg / (total_pos + 1e-8)
    print(f"[Train] Class balance → Neg: {int(total_neg)}, Pos: {int(total_pos)}, "
          f"pos_weight: {weight:.2f}")
    return torch.tensor([weight], dtype=torch.float32)


class EarlyStopping:
    """
    Monitors validation loss and stops training when it stops improving.
    Also saves the best model checkpoint.
    """

    def __init__(self, patience: int = config.EARLY_STOPPING_PATIENCE,
                 min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state = None

    def step(self, val_loss: float, model: nn.Module) -> bool:
        """
        Call after each epoch with the validation loss.

        Returns True if training should stop.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            # Deep copy the model state
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"[EarlyStopping] No improvement for {self.patience} epochs. "
                      f"Best val loss: {self.best_loss:.4f}")
                return True
            return False

    def restore_best(self, model: nn.Module):
        """Load the best model weights back into the model."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
            print("[EarlyStopping] Restored best model weights.")


# ─────────────────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model: HybridGridStressModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> dict:
    """
    Full training loop with early stopping and validation monitoring.

    Parameters
    ----------
    model        : The hybrid model
    train_loader : Training DataLoader
    val_loader   : Validation DataLoader
    device       : 'cpu', 'cuda', or 'mps'

    Returns
    -------
    history : dict with keys 'train_loss', 'val_loss', 'val_auc' (lists per epoch)
    """
    model = model.to(device)
    print(f"[Train] Model has {model.count_parameters():,} trainable parameters")
    print(f"[Train] Device: {device}")

    # Compute class weight for imbalanced data
    if config.POS_WEIGHT is not None:
        pos_weight = torch.tensor([config.POS_WEIGHT], dtype=torch.float32).to(device)
    else:
        pos_weight = compute_pos_weight(train_loader).to(device)

    # Loss function: BCEWithLogitsLoss combines sigmoid + BCE and is numerically
    # stable.  pos_weight up-weights the positive (stress event) class.
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Optimizer: AdamW with weight decay for L2 regularization
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    # Learning rate scheduler: reduce LR when validation loss plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE)

    history = {"train_loss": [], "val_loss": [], "val_auc": []}

    for epoch in range(1, config.NUM_EPOCHS + 1):
        epoch_start = time.time()

        # ---- Training Phase ----
        model.train()
        running_loss = 0.0
        n_batches = 0

        for seq, tab, labels in train_loader:
            seq = seq.to(device)
            tab = tab.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(seq, tab).squeeze(-1)  # (batch,)
            loss = criterion(logits, labels)
            loss.backward()

            # Gradient clipping to stabilize RNN training
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            running_loss += loss.item()
            n_batches += 1

        avg_train_loss = running_loss / n_batches

        # ---- Validation Phase ----
        val_loss, val_auc = evaluate_epoch(model, val_loader, criterion, device)

        # Update LR scheduler
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # Record history
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        elapsed = time.time() - epoch_start
        print(f"  Epoch {epoch:3d}/{config.NUM_EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val AUC: {val_auc:.4f} | "
              f"LR: {current_lr:.1e} | "
              f"{elapsed:.1f}s")

        # Check early stopping
        if early_stopping.step(val_loss, model):
            break

    # Restore the best model
    early_stopping.restore_best(model)

    # Save the final model
    save_path = os.path.join(config.MODEL_DIR, "best_model.pt")
    torch.save(model.state_dict(), save_path)
    print(f"[Train] Saved best model to {save_path}")

    return history


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple:
    """
    Run a single evaluation pass over a DataLoader.
    Returns (average_loss, roc_auc_score).
    """
    model.eval()
    running_loss = 0.0
    n_batches = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for seq, tab, labels in loader:
            seq = seq.to(device)
            tab = tab.to(device)
            labels = labels.to(device)

            logits = model(seq, tab).squeeze(-1)
            loss = criterion(logits, labels)
            running_loss += loss.item()
            n_batches += 1

            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / max(n_batches, 1)

    # ROC-AUC — handle edge case where only one class is present
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    if len(np.unique(all_labels)) < 2:
        auc = 0.5
    else:
        auc = roc_auc_score(all_labels, all_probs)

    return avg_loss, auc


# ─────────────────────────────────────────────────────────────────────────────
# Full Evaluation on Test Set
# ─────────────────────────────────────────────────────────────────────────────

def find_optimal_threshold(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Use the validation set to find the probability threshold that maximizes F1.
    This is important for imbalanced classification where 0.5 may not be optimal.
    """
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for seq, tab, labels in val_loader:
            seq = seq.to(device)
            tab = tab.to(device)
            probs = torch.sigmoid(model(seq, tab).squeeze(-1)).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Search over precision-recall curve thresholds
    precisions, recalls, thresholds = precision_recall_curve(all_labels, all_probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    print(f"[Eval] Optimal threshold (max F1 on val): {best_threshold:.3f}")
    return best_threshold


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """
    Comprehensive evaluation on the test set.

    Returns a dict with all metrics and raw predictions for visualization.
    """
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for seq, tab, labels in test_loader:
            seq = seq.to(device)
            tab = tab.to(device)
            probs = torch.sigmoid(model(seq, tab).squeeze(-1)).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels).astype(int)
    all_preds = (all_probs >= threshold).astype(int)

    # Compute metrics
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5
    cm = confusion_matrix(all_labels, all_preds)

    print("\n" + "=" * 60)
    print("  TEST SET EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Threshold:  {threshold:.3f}")
    print(f"  Precision:  {precision:.4f}")
    print(f"  Recall:     {recall:.4f}")
    print(f"  F1 Score:   {f1:.4f}")
    print(f"  ROC AUC:    {auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0,0]:>6d}   FP={cm[0,1]:>6d}")
    print(f"    FN={cm[1,0]:>6d}   TP={cm[1,1]:>6d}")
    print("=" * 60)

    report = classification_report(
        all_labels, all_preds, target_names=["Normal", "Stress Event"],
        zero_division=0,
    )
    print("\n  Classification Report:")
    print(report)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "probabilities": all_probs,
        "labels": all_labels,
        "predictions": all_preds,
        "threshold": threshold,
    }
