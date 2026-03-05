"""
script3_dataset_builder.py
===========================
Read the labeled split files produced by script2, extract overlapping
60-bar sequences (same trading session only), and store them in
compressed HDF5 files for memory-efficient streaming during training.

Outputs
-------
    datasets/
        train.h5   (datasets "X": float32, "y": int8)
        val.h5
        test.h5
    datasets/class_weights.npy   ← inverse-frequency weights for training loss

Sequence rules
--------------
  * Each sequence has length SEQ_LEN (default 60).
  * The feature vector is the normalised log return (norm_return).
  * ALL bars in a sequence must belong to the same calendar date.
  * Sequences are sampled every STRIDE bars (default 1 = fully overlapping).
    Increase STRIDE to reduce dataset size (e.g. STRIDE=5 → 5× smaller).
  * Rows whose 'rolling_std' is NaN are excluded (insufficient history).

HDF5 layout
-----------
  Each file contains two resizable, gzip-compressed datasets:
      "X"  shape (N, SEQ_LEN)  dtype float32   – normalised return sequences
      "y"  shape (N,)           dtype int8      – label codes (0=HOLD,1=BUY,2=SELL)

Dependencies
------------
    pip install h5py tqdm
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).parent
LABELED_DIR  = SCRIPT_DIR / "labeled"
DATASET_DIR  = SCRIPT_DIR / "datasets"

SEQ_LEN      = 60     # input window length (bars)
STRIDE       = 1      # step between successive sequences (increase to sub-sample)
CHUNK_ROWS   = 50_000 # HDF5 chunk size (rows)

LABEL_NAMES  = {0: "HOLD", 1: "BUY", 2: "SELL"}

# ---------------------------------------------------------------------------
# HDF5 helpers
# ---------------------------------------------------------------------------

def _create_h5(path: Path, seq_len: int) -> h5py.File:
    f = h5py.File(path, "w")
    f.create_dataset(
        "X",
        shape=(0, seq_len),
        maxshape=(None, seq_len),
        dtype="float32",
        chunks=(CHUNK_ROWS, seq_len),
        compression="gzip",
        compression_opts=4,
    )
    f.create_dataset(
        "y",
        shape=(0,),
        maxshape=(None,),
        dtype="int8",
        chunks=(CHUNK_ROWS,),
        compression="gzip",
        compression_opts=4,
    )
    return f


def _append_to_h5(f: h5py.File, X_chunk: np.ndarray, y_chunk: np.ndarray) -> None:
    """Resize and append a batch of sequences."""
    cur = f["X"].shape[0]
    new = cur + len(X_chunk)
    f["X"].resize(new, axis=0)
    f["y"].resize(new, axis=0)
    f["X"][cur:new] = X_chunk
    f["y"][cur:new] = y_chunk


# ---------------------------------------------------------------------------
# Sequence extraction
# ---------------------------------------------------------------------------

def extract_sequences(
    df: pd.DataFrame,
    seq_len: int = SEQ_LEN,
    stride: int = STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract non-cross-session sequences from a single labeled ticker DataFrame.

    Parameters
    ----------
    df      DataFrame with index=datetime, columns including
            'norm_return', 'rolling_std', 'label'
    seq_len Length of each input sequence.
    stride  Step between successive sequence end-points.

    Returns
    -------
    X   float32 array  shape (M, seq_len)
    y   int8    array  shape (M,)
    """
    X_list: list[np.ndarray] = []
    y_list: list[int]        = []

    norm_ret    = df["norm_return"].to_numpy(dtype=np.float32)
    labels      = df["label"].to_numpy(dtype=np.int8)
    roll_std    = df["rolling_std"].to_numpy(dtype=np.float64)
    dates       = df.index.normalize()  # DatetimeIndex of calendar dates

    # Group indices by calendar date for efficient per-session iteration
    date_values = dates.to_numpy()

    unique_dates, first_idx = np.unique(
        date_values, return_index=True
    )
    # Build start/end index pairs for each session
    last_idx = np.append(first_idx[1:], len(df))

    for start, end in zip(first_idx, last_idx):
        session_len = end - start
        if session_len < seq_len:
            continue  # not enough bars in this session

        # Global indices for this session
        g = np.arange(start, end)
        # Positions within the session (0-indexed) for valid sequence endpoints
        for local_j in range(seq_len - 1, session_len, stride):
            global_j = start + local_j

            # Skip if rolling_std is NaN at this bar (insufficient history)
            if np.isnan(roll_std[global_j]):
                continue

            seq = norm_ret[global_j - seq_len + 1 : global_j + 1]

            # Skip if any NaN survives (e.g. first few bars of the entire split)
            if np.any(~np.isfinite(seq)):
                continue

            X_list.append(seq)
            y_list.append(int(labels[global_j]))

    if not X_list:
        return np.empty((0, seq_len), dtype=np.float32), np.empty(0, dtype=np.int8)

    return np.stack(X_list).astype(np.float32), np.array(y_list, dtype=np.int8)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # Accumulate training labels to compute class weights after the loop
    train_labels_all: list[np.ndarray] = []

    for split in ("train", "val", "test"):
        src_files = sorted((LABELED_DIR / split).glob("*.csv"))
        if not src_files:
            print(f"[{split}] No labeled files found – skipping.")
            continue

        h5_path = DATASET_DIR / f"{split}.h5"
        print(f"\n=== {split.upper()} ({len(src_files)} tickers) -> {h5_path} ===")

        label_counts = np.zeros(3, dtype=np.int64)

        with _create_h5(h5_path, SEQ_LEN) as h5f:
            for path in tqdm(src_files, desc=split, unit="ticker"):
                ticker = path.stem
                df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
                
                # Ensure index is DatetimeIndex
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index)

                X, y = extract_sequences(df, SEQ_LEN, STRIDE)
                if len(X) == 0:
                    continue

                _append_to_h5(h5f, X, y)

                for code in range(3):
                    label_counts[code] += int((y == code).sum())

            total_seqs = h5f["X"].shape[0]

        print(f"  Total sequences : {total_seqs:,}")
        for code, name in LABEL_NAMES.items():
            n = label_counts[code]
            pct = 100.0 * n / total_seqs if total_seqs else 0.0
            print(f"  {name:4s} ({code}): {n:8,}  ({pct:5.1f}%)")

        if split == "train":
            # Reconstruct flat label array for class-weight computation
            # (we stored in HDF5 already; re-derive from counts)
            train_labels_all = label_counts

    # ------------------------------------------------------------------
    # Class weights: inverse-frequency weighting  w_c = N / (C * n_c)
    # ------------------------------------------------------------------
    counts = train_labels_all  # numpy int64 array of length 3
    n_classes = 3
    n_total   = counts.sum()
    weights   = np.where(counts > 0, n_total / (n_classes * counts), 0.0)
    weights   = (weights / weights.sum() * n_classes).astype(np.float32)  # normalised

    weights_path = DATASET_DIR / "class_weights.npy"
    np.save(weights_path, weights)
    print(f"\nClass weights saved -> {weights_path}")
    for code, name in LABEL_NAMES.items():
        print(f"  {name:4s} ({code}): weight = {weights[code]:.4f}")

    print("\nScript 3 complete.")


if __name__ == "__main__":
    main()
