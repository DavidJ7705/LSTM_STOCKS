"""
script1_data_preparation.py
============================
Load raw 1-minute OHLCV CSV files, retain only market-hours Close data,
compute intra-session log returns (no overnight gaps), fit a StandardScaler
on the training period only, normalise all splits, and write out:

    processed/
        scaler.pkl
        train/<TICKER>.csv   (columns: log_return, norm_return)
        val/<TICKER>.csv
        test/<TICKER>.csv

Date split (5-year window: 2020-12-28 -> 2025-12-23):
    Train : 2020-12-28 -> 2022-12-31  (~years 1-2)
    Val   : 2023-01-01 -> 2023-12-31  (~year  3)
    Test  : 2024-01-01 -> 2025-12-23  (~years 4-5)

NOTE: The user requested "years 1-3 train / year 4 val / year 5 test".
      Adjust TRAIN_END / VAL_END below to match your preferred boundary.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent

RAW_DIR  = SCRIPT_DIR.parent / "updatedTickerData" / "updatedTickerData"
PROC_DIR = SCRIPT_DIR / "processed"

MARKET_OPEN  = "09:30"
MARKET_CLOSE = "16:00"

# Inclusive upper bounds for each split.
# Data runs 2020-12-28 -> 2025-12-23 (approx 5 years).
# Adjust these timestamps to move the cut-points.
TRAIN_END = pd.Timestamp("2022-12-31 23:59:59")   # end of year ~2
VAL_END   = pd.Timestamp("2023-12-31 23:59:59")   # end of year ~3
# Test covers everything after VAL_END

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_raw(path: Path) -> pd.DataFrame:
    """Read a raw ticker CSV, keep only the Close column inside market hours."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()
    df = df.between_time(MARKET_OPEN, MARKET_CLOSE)
    return df[["Close"]].copy()


def compute_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute log returns and null out the first bar of every trading session
    so that overnight gaps never enter the return series.

    A 'session start' bar is any bar whose calendar date differs from the
    previous bar's calendar date.
    """
    df = df.copy()
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))

    dates = pd.Series(df.index.normalize(), index=df.index)
    session_start = dates != dates.shift(1)
    df.loc[session_start, "log_return"] = np.nan

    return df[["log_return"]]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    for split in ("train", "val", "test"):
        (PROC_DIR / split).mkdir(parents=True, exist_ok=True)

    csv_files = sorted(RAW_DIR.glob("*_1min.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No '*_1min.csv' files found in {RAW_DIR.resolve()}. "
            "Check the RAW_DIR path."
        )
    print(f"Found {len(csv_files)} ticker file(s) in {RAW_DIR}.\n")

    # ------------------------------------------------------------------
    # Pass 1 – load every ticker, compute log returns, accumulate training
    # returns so we can fit the scaler on training data only.
    # ------------------------------------------------------------------
    train_returns: list[np.ndarray] = []
    ticker_frames: dict[str, pd.DataFrame] = {}

    for path in csv_files:
        ticker = path.stem.replace("_1min", "")
        raw = load_raw(path)
        lr  = compute_log_returns(raw)

        # Drop first-of-session NaN rows; keep the index (datetime) intact.
        lr.dropna(inplace=True)

        ticker_frames[ticker] = lr

        train_mask = lr.index <= TRAIN_END
        train_vals = lr.loc[train_mask, "log_return"].to_numpy()
        train_returns.append(train_vals)

        n_train = train_mask.sum()
        n_val   = ((lr.index > TRAIN_END) & (lr.index <= VAL_END)).sum()
        n_test  = (lr.index > VAL_END).sum()
        print(f"  {ticker:10s}  total={len(lr):7,}  "
              f"train={n_train:6,}  val={n_val:6,}  test={n_test:6,}")

    # ------------------------------------------------------------------
    # Fit scaler exclusively on training log returns.
    # ------------------------------------------------------------------
    all_train_flat = np.concatenate(train_returns).reshape(-1, 1)
    print(f"\nFitting StandardScaler on {len(all_train_flat):,} training observations …")

    scaler = StandardScaler()
    scaler.fit(all_train_flat)
    print(f"  mean={scaler.mean_[0]:.6f}   std={scaler.scale_[0]:.6f}")

    scaler_path = PROC_DIR / "scaler.pkl"
    with open(scaler_path, "wb") as fh:
        pickle.dump(scaler, fh)
    print(f"  Scaler saved -> {scaler_path}\n")

    # ------------------------------------------------------------------
    # Pass 2 – normalise and write each split.
    # ------------------------------------------------------------------
    for ticker, lr in ticker_frames.items():
        lr = lr.copy()
        lr["norm_return"] = scaler.transform(lr[["log_return"]]).ravel()

        splits = {
            "train": lr[lr.index <= TRAIN_END],
            "val":   lr[(lr.index > TRAIN_END) & (lr.index <= VAL_END)],
            "test":  lr[lr.index > VAL_END],
        }

        for split, data in splits.items():
            out_path = PROC_DIR / split / f"{ticker}.csv"
            data.to_csv(out_path)

    print("Splits written to processed/{train,val,test}/")
    print("\nScript 1 complete.")


if __name__ == "__main__":
    main()
