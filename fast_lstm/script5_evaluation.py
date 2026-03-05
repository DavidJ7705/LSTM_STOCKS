"""
script5_evaluation.py
======================
Load the best LSTM checkpoint and evaluate it on the held-out test set.

Reports
-------
  * Per-class precision, recall, F1 (sklearn classification_report)
  * Macro and weighted averages
  * Confusion matrix
  * Overall accuracy
  * Training-history curves saved as PNG (if matplotlib is available)

Outputs
-------
    results/
        evaluation_report.txt
        confusion_matrix.npy
        training_curves.png      (if matplotlib installed)

Dependencies
------------
    pip install torch h5py numpy scikit-learn matplotlib tqdm
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    import sklearn.metrics as skm
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("scikit-learn not found – basic metrics only.")

try:
    import matplotlib
    matplotlib.use("Agg")                    # non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ---------------------------------------------------------------------------
# Configuration  (must match script4)
# ---------------------------------------------------------------------------
SCRIPT_DIR  = Path(__file__).parent
DATASET_DIR = SCRIPT_DIR / "datasets"
MODEL_DIR   = SCRIPT_DIR / "models"
RESULTS_DIR = SCRIPT_DIR / "results"

BATCH_SIZE  = 4096
NUM_WORKERS = 0
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_NAMES = ["HOLD", "BUY", "SELL"]

# ---------------------------------------------------------------------------
# Dataset  (identical to script4)
# ---------------------------------------------------------------------------

class HDF5Dataset(Dataset):
    def __init__(self, h5_path: Path) -> None:
        self.h5_path = str(h5_path)
        self._file: h5py.File | None = None
        with h5py.File(h5_path, "r") as f:
            self._len = f["X"].shape[0]

    def _open(self) -> h5py.File:
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int):
        f = self._open()
        x = torch.tensor(f["X"][idx], dtype=torch.float32).unsqueeze(-1)
        y = torch.tensor(int(f["y"][idx]), dtype=torch.long)
        return x, y


# ---------------------------------------------------------------------------
# Model  (identical to script4)
# ---------------------------------------------------------------------------

class TradingLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout, **_) -> None:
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out    = out[:, -1, :]
        out    = self.norm(out)
        out    = self.dropout(out)
        return self.fc(out)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_preds  = []
    all_labels = []
    all_probs  = []

    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for X_batch, y_batch in loader:
            logits  = model(X_batch.to(device))
            probs   = softmax(logits)
            preds   = logits.argmax(dim=1)

            all_preds.append(preds.cpu().numpy())
            all_labels.append(y_batch.numpy())
            all_probs.append(probs.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    return y_true, y_pred, y_prob


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Minimal metrics without scikit-learn."""
    lines = []
    accuracy = (y_true == y_pred).mean()
    lines.append(f"Overall accuracy : {accuracy:.4f}  ({100*accuracy:.2f}%)")
    for code, name in enumerate(LABEL_NAMES):
        mask = y_true == code
        if mask.sum() == 0:
            continue
        tp   = ((y_pred == code) & mask).sum()
        fp   = ((y_pred == code) & ~mask).sum()
        fn   = ((y_pred != code) & mask).sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        lines.append(f"  {name:4s}  precision={prec:.4f}  recall={rec:.4f}  f1={f1:.4f}  "
                     f"support={mask.sum():,}")
    return "\n".join(lines)


def confusion_text(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """3×3 confusion matrix as formatted text."""
    n = len(LABEL_NAMES)
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    header = "          " + "  ".join(f"Pred-{LABEL_NAMES[j]:4s}" for j in range(n))
    rows   = [header, "-" * len(header)]
    for i in range(n):
        row = f"True-{LABEL_NAMES[i]:4s}  " + "  ".join(f"{cm[i,j]:10,}" for j in range(n))
        rows.append(row)
    return "\n".join(rows)


def plot_training_curves(history: dict, out_path: Path) -> None:
    if not HAS_MPL:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"],   label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"],   label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Training curves saved -> {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load checkpoint
    # ------------------------------------------------------------------
    ckpt_path = MODEL_DIR / "lstm_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt   = torch.load(ckpt_path, map_location=DEVICE)
    config = ckpt["config"]
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}")
    print(f"Model config: {config}")

    model = TradingLSTM(**config).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # ------------------------------------------------------------------
    # Test DataLoader
    # ------------------------------------------------------------------
    test_ds = HDF5Dataset(DATASET_DIR / "test.h5")
    print(f"Test sequences: {len(test_ds):,}")

    test_loader = DataLoader(
        test_ds,
        batch_size  = BATCH_SIZE,
        shuffle     = False,
        num_workers = NUM_WORKERS,
        pin_memory  = DEVICE.type == "cuda",
    )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    print("Running inference …")
    y_true, y_pred, y_prob = run_inference(model, test_loader, DEVICE)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("TEST SET EVALUATION REPORT")
    lines.append("=" * 60)

    if HAS_SKLEARN:
        report = skm.classification_report(
            y_true, y_pred,
            target_names = LABEL_NAMES,
            digits       = 4,
            zero_division = 0,
        )
        lines.append(report)
        cm = skm.confusion_matrix(y_true, y_pred)
        np.save(RESULTS_DIR / "confusion_matrix.npy", cm)
    else:
        lines.append(basic_metrics(y_true, y_pred))
        lines.append("")
        cm = None

    lines.append(confusion_text(y_true, y_pred))
    lines.append("")

    # Per-class prediction distribution
    pred_counts = np.bincount(y_pred, minlength=3)
    true_counts = np.bincount(y_true, minlength=3)
    lines.append("Label distribution in test set:")
    for code, name in enumerate(LABEL_NAMES):
        lines.append(
            f"  {name:4s}  true={true_counts[code]:8,}  predicted={pred_counts[code]:8,}"
        )

    report_text = "\n".join(lines)
    print(report_text)

    report_path = RESULTS_DIR / "evaluation_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nReport saved -> {report_path}")

    # ------------------------------------------------------------------
    # Training curves (if history file exists)
    # ------------------------------------------------------------------
    history_path = MODEL_DIR / "training_history.npy"
    if history_path.exists():
        history = np.load(history_path, allow_pickle=True).item()
        plot_training_curves(history, RESULTS_DIR / "training_curves.png")

    print("Script 5 complete.")


if __name__ == "__main__":
    main()
