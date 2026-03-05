"""
script2_labeling.py
====================
Read the normalised split files produced by script1, compute volatility-
adaptive Take-Profit / Stop-Loss thresholds, and assign Buy / Hold / Sell
labels by simulating a 30-bar lookahead on the log-return path.

Outputs
-------
    labeled/
        train/<TICKER>.csv   (adds columns: rolling_std, label)
        val/<TICKER>.csv
        test/<TICKER>.csv

Label encoding
--------------
    0 = HOLD
    1 = BUY   (cumulative return first reaches +TP within the window)
    2 = SELL  (cumulative return first reaches -SL within the window)

Volatility / TP-SL rule
-----------------------
    rolling_std[i] = std( log_return[i-LOOKBACK : i-1] )
                     ← trailing window, shift(1) so bar i is EXCLUDED

    TP[i] = MULTIPLIER * rolling_std[i]
    SL[i] = MULTIPLIER * rolling_std[i]

    Rows where rolling_std is NaN (insufficient history) are labelled HOLD
    and will be filtered out by script3.

Performance note
----------------
The forward-return matrix is built with fully vectorised NumPy operations
(no Python-level loop over individual bars).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR  = Path(__file__).parent
PROC_DIR    = SCRIPT_DIR / "processed"
LABELED_DIR = SCRIPT_DIR / "labeled"

LOOKBACK    = 60     # bars used for rolling-std estimate
LOOKAHEAD   = 30     # bars to simulate forward
MULTIPLIER  = 1.5    # TP = SL = MULTIPLIER * rolling_std

# Label codes (used in the saved CSV and throughout the pipeline)
HOLD = 0
BUY  = 1
SELL = 2

# ---------------------------------------------------------------------------
# Core labelling logic (fully vectorised)
# ---------------------------------------------------------------------------

def _build_forward_matrix(
    log_returns: np.ndarray,
    dates_ord: np.ndarray,       # integer ordinals for fast comparison
    lookahead: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build two (n, lookahead) arrays:
        forward_ret[i, k]   = log_return at bar i + k + 1 (same session, 0 otherwise)
        forward_valid[i, k] = True  iff the bar exists AND is on the same calendar date

    Uses broadcasting – no Python loop over bars.
    """
    n = len(log_returns)
    k_vec = np.arange(lookahead)             # (lookahead,)
    i_vec = np.arange(n)                     # (n,)

    # j_mat[i, k] = i + k + 1   shape (n, lookahead)
    j_mat = i_vec[:, None] + k_vec[None, :] + 1

    in_bounds     = j_mat < n                              # (n, lookahead) bool
    j_safe        = np.clip(j_mat, 0, n - 1)              # avoid out-of-range indexing

    # Same-session check via date ordinals
    same_session  = (dates_ord[j_safe] == dates_ord[:, None]) & in_bounds

    forward_ret   = np.where(same_session, log_returns[j_safe], 0.0).astype(np.float32)
    return forward_ret, same_session


def label_ticker(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a per-ticker DataFrame with columns [log_return, norm_return],
    return it extended with [rolling_std, label].

    The rolling std uses .shift(1) so that bar i's own return is NOT part
    of the volatility estimate at bar i.
    """
    df = df.copy()

    # --- Volatility estimate (trailing window, current bar excluded) --------
    df["rolling_std"] = (
        df["log_return"]
        .shift(1)
        .rolling(window=LOOKBACK, min_periods=LOOKBACK)
        .std()
    )

    log_returns = df["log_return"].to_numpy(dtype=np.float64)
    rolling_std = df["rolling_std"].to_numpy(dtype=np.float64)

    # Convert index dates to integer ordinals for fast vectorised comparison
    dates_ord   = np.array([ts.toordinal() for ts in df.index], dtype=np.int32)

    n = len(df)

    # --- Build forward-return matrix ----------------------------------------
    forward_ret, forward_valid = _build_forward_matrix(log_returns, dates_ord, LOOKAHEAD)

    # Cumulative log return from bar i+1 … i+k+1  (shape n × lookahead)
    cum_ret = np.cumsum(forward_ret, axis=1).astype(np.float64)

    # TP / SL threshold per row (rows with NaN std → inf so they stay HOLD)
    tp_sl   = np.where(np.isnan(rolling_std), np.inf, MULTIPLIER * rolling_std)
    tp_sl2d = tp_sl[:, None]                  # (n, 1) for broadcasting

    # Crossing flags (only valid same-session future bars count)
    buy_cross  = (cum_ret >=  tp_sl2d) & forward_valid   # (n, lookahead)
    sell_cross = (cum_ret <= -tp_sl2d) & forward_valid

    has_buy  = buy_cross.any(axis=1)
    has_sell = sell_cross.any(axis=1)

    # Index of the FIRST crossing for each row (argmax on bool returns first True)
    first_buy  = np.argmax(buy_cross,  axis=1)   # 0 when has_buy  is False (ignored)
    first_sell = np.argmax(sell_cross, axis=1)   # 0 when has_sell is False (ignored)

    # Assign labels -----------------------------------------------------------
    labels = np.full(n, HOLD, dtype=np.int8)

    labels[has_buy  & ~has_sell] = BUY
    labels[~has_buy &  has_sell] = SELL

    # Both crossed: whichever comes first wins
    both = has_buy & has_sell
    labels[both & (first_buy <= first_sell)] = BUY
    labels[both & (first_buy >  first_sell)] = SELL

    df["label"] = labels
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    for split in ("train", "val", "test"):
        (LABELED_DIR / split).mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        src_files = sorted((PROC_DIR / split).glob("*.csv"))
        if not src_files:
            print(f"[{split}] No processed files found – skipping.")
            continue

        print(f"\n=== {split.upper()} ({len(src_files)} tickers) ===")

        for path in tqdm(src_files, desc=split, unit="ticker"):
            ticker = path.stem

            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            
            # Skip empty files
            if len(df) == 0:
                continue
                
            labeled = label_ticker(df)
            labeled.to_csv(LABELED_DIR / split / f"{ticker}.csv")

            counts = labeled["label"].value_counts().to_dict()
            hold_n = counts.get(HOLD, 0)
            buy_n  = counts.get(BUY,  0)
            sell_n = counts.get(SELL, 0)
            total  = len(labeled)
            
            if total == 0:
                continue
                
            print(
                f"  {ticker:10s}  total={total:7,}  "
                f"HOLD={hold_n:6,} ({100*hold_n/total:5.1f}%)  "
                f"BUY={buy_n:6,} ({100*buy_n/total:5.1f}%)  "
                f"SELL={sell_n:6,} ({100*sell_n/total:5.1f}%)"
            )

    print("\nScript 2 complete.")


if __name__ == "__main__":
    main()
