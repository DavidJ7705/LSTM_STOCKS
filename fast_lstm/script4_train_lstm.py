"""
script4_train_lstm.py
======================
Train a 2-layer LSTM classifier on the HDF5 datasets produced by script3.

Architecture
------------
    Input  : (batch, SEQ_LEN=60, 1)   normalised log-return sequence
    LSTM   : 1 layer,  64 hidden units
    Output : linear -> 3 classes (HOLD=0, BUY=1, SELL=2)

Training details
----------------
  * WeightedRandomSampler  to tackle class imbalance at the batch level
  * CrossEntropyLoss with class weights for additional bias correction
  * Adam optimiser + ReduceLROnPlateau scheduler
  * Early stopping (patience = 10 epochs)
  * Best model saved as models/lstm_best.pt (by lowest validation loss)

Outputs
-------
    models/
        lstm_best.pt          – best checkpoint (state_dict + config)
        training_history.npy  – dict of train/val loss and accuracy arrays

Dependencies
------------
    pip install torch h5py numpy tqdm
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR    = Path(__file__).parent
DATASET_DIR   = SCRIPT_DIR / "datasets"
MODEL_DIR     = SCRIPT_DIR / "models"

SEQ_LEN       = 60
INPUT_SIZE    = 1       # single feature: normalised log return
HIDDEN_SIZE   = 64
NUM_LAYERS    = 1
DROPOUT       = 0.3
NUM_CLASSES   = 3

BATCH_SIZE    = 4096  # reduce to 2048 if GPU OOM
MAX_EPOCHS    = 50
LR            = 1e-3
LR_PATIENCE   = 5       # epochs before LR reduction
LR_FACTOR     = 0.5
ES_PATIENCE   = 15      # early-stopping patience (epochs)
MIN_LR        = 1e-6

NUM_WORKERS   = 0       # set >0 if HDF5 thread-safety is confirmed on your OS
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class HDF5Dataset(Dataset):
    """
    Lazy-loading PyTorch Dataset backed by a compressed HDF5 file.

    The HDF5 file is opened once per process (lazily on first __getitem__
    call), which is compatible with DataLoader(num_workers > 0) because
    each worker gets its own process with its own file handle.
    """

    def __init__(self, h5_path: Path) -> None:
        self.h5_path = str(h5_path)
        self._file: h5py.File | None = None

        # Read length and labels up-front (fast, low-memory)
        with h5py.File(h5_path, "r") as f:
            self._len    = f["X"].shape[0]
            self._labels = f["y"][:]        # int8 array – used for sampler weights

    # ------------------------------------------------------------------
    def _open(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int):
        f = self._open()
        x = torch.tensor(f["X"][idx], dtype=torch.float32).unsqueeze(-1)  # (60, 1)
        y = torch.tensor(int(f["y"][idx]), dtype=torch.long)
        return x, y

    @property
    def labels(self) -> np.ndarray:
        return self._labels


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class TradingLSTM(nn.Module):
    def __init__(
        self,
        input_size:  int = INPUT_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        num_layers:  int = NUM_LAYERS,
        num_classes: int = NUM_CLASSES,
        dropout:     float = DROPOUT,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.norm    = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, num_classes)

        self.config = dict(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            num_classes = num_classes,
            dropout     = dropout,
            seq_len     = SEQ_LEN,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        out    = out[:, -1, :]         # last timestep: (batch, hidden)
        out    = self.norm(out)
        out    = self.dropout(out)
        return self.fc(out)            # (batch, num_classes)


# ---------------------------------------------------------------------------
# Sampler helpers
# ---------------------------------------------------------------------------

def make_weighted_sampler(labels: np.ndarray) -> WeightedRandomSampler:
    """
    Over-sample minority classes so every batch has a more balanced class
    distribution, complementing the weighted loss.
    """
    class_counts = np.bincount(labels.astype(np.int64), minlength=NUM_CLASSES)
    class_counts = np.where(class_counts == 0, 1, class_counts)   # avoid div/0
    class_weight = 1.0 / class_counts

    sample_weights = class_weight[labels.astype(np.int64)]
    sampler = WeightedRandomSampler(
        weights     = torch.from_numpy(sample_weights).float(),
        num_samples = len(labels),
        replacement = True,
    )
    return sampler


# ---------------------------------------------------------------------------
# Training / validation loops
# ---------------------------------------------------------------------------

def run_epoch(
    model:      nn.Module,
    loader:     DataLoader,
    criterion:  nn.Module,
    optimiser:  torch.optim.Optimizer | None,
    device:     torch.device,
    training:   bool,
) -> tuple[float, float]:
    """Return (mean_loss, accuracy) for one pass through `loader`."""
    model.train(training)
    total_loss = 0.0
    correct    = 0
    total      = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(X_batch)
            loss   = criterion(logits, y_batch)

            if training and optimiser is not None:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()

            total_loss += loss.item() * len(y_batch)
            preds       = logits.argmax(dim=1)
            correct    += (preds == y_batch).sum().item()
            total      += len(y_batch)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")

    # ------------------------------------------------------------------
    # Datasets & DataLoaders
    # ------------------------------------------------------------------
    train_ds = HDF5Dataset(DATASET_DIR / "train.h5")
    val_ds   = HDF5Dataset(DATASET_DIR / "val.h5")

    print(f"Train sequences : {len(train_ds):,}")
    print(f"Val   sequences : {len(val_ds):,}")

    train_sampler = make_weighted_sampler(train_ds.labels)

    train_loader = DataLoader(
        train_ds,
        batch_size  = BATCH_SIZE,
        sampler     = train_sampler,        # replaces shuffle=True
        num_workers = NUM_WORKERS,
        pin_memory  = DEVICE.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = BATCH_SIZE * 2,
        shuffle     = False,
        num_workers = NUM_WORKERS,
        pin_memory  = DEVICE.type == "cuda",
    )

    # ------------------------------------------------------------------
    # Class-weighted loss (double defence alongside sampler)
    # ------------------------------------------------------------------
    weights_path = DATASET_DIR / "class_weights.npy"
    if weights_path.exists():
        cw = torch.tensor(np.load(weights_path), dtype=torch.float32).to(DEVICE)
        print(f"Loaded class weights: HOLD={cw[0]:.3f}  BUY={cw[1]:.3f}  SELL={cw[2]:.3f}")
    else:
        cw = None
        print("No class_weights.npy found – using uniform loss weights.")

    criterion = nn.CrossEntropyLoss(weight=cw)

    # ------------------------------------------------------------------
    # Model, optimiser, scheduler
    # ------------------------------------------------------------------
    model     = TradingLSTM().to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=LR_FACTOR,
        patience=LR_PATIENCE, min_lr=MIN_LR,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}\n")

    # ------------------------------------------------------------------
    # Training loop with early stopping
    # ------------------------------------------------------------------
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val_loss = float("inf")
    es_counter    = 0
    best_epoch    = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()

        tr_loss, tr_acc = run_epoch(
            model, train_loader, criterion, optimiser, DEVICE, training=True
        )
        vl_loss, vl_acc = run_epoch(
            model, val_loader, criterion, None, DEVICE, training=False
        )

        scheduler.step(vl_loss)
        current_lr = optimiser.param_groups[0]["lr"]
        elapsed    = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)

        print(
            f"Epoch {epoch:3d}/{MAX_EPOCHS}  "
            f"train loss={tr_loss:.4f}  acc={tr_acc:.4f}  |  "
            f"val loss={vl_loss:.4f}  acc={vl_acc:.4f}  "
            f"lr={current_lr:.2e}  [{elapsed:.1f}s]"
        )

        # -- Checkpoint ---------------------------------------------------
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_epoch    = epoch
            es_counter    = 0
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(), "config": model.config},
                MODEL_DIR / "lstm_best.pt",
            )
        else:
            es_counter += 1
            if es_counter >= ES_PATIENCE:
                print(f"\nEarly stopping triggered. Best epoch: {best_epoch}.")
                break

    np.save(MODEL_DIR / "training_history.npy", history)
    print(f"\nBest checkpoint saved -> {MODEL_DIR / 'lstm_best.pt'} (epoch {best_epoch})")
    print("Script 4 complete.")


if __name__ == "__main__":
    main()
