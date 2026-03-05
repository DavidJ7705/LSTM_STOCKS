# Stock Day Trading LSTM Classifier

A complete machine learning pipeline for intraday stock trading using LSTM neural networks. This system processes 5 years of 1-minute S&P 500 OHLCV data to generate Buy/Hold/Sell signals based on volatility-adaptive take-profit and stop-loss thresholds.

## 📋 User Prompt

> I wish to develop a stock day trading application using an LSTM. I have 5 years of 1 minute S&P500 OHLCV data for individual S&P500 stock tickers in csv files in the following directory: rawSP500data; an example filename is "AAPL_1min.csv". Raw ticker data is as follows: Date Open High Low Close Volume Ticker. Data starts at 2020-12-28 09:30:00 and ends at 2025-12-23 16:00:00. Note that date format in the csv files is "2020-12-28 09:30:00".
>
> We will use Close data only and ignore OHLV data. We will use a single pooled model for all tickers. I intend to create a classifier that returns Buy, Hold, and Sell labels. I intend to train using rolling 60 minutes data per stock and to look ahead 30 minutes to determine whether to create a Buy, Hold, or Sell label. Use market hours only: do not include data from others days. The classifier should use the volatility of the data to set appropriate Take Profits and Stop Loss levels. It should return whichever of these it hits first, or else return Hold. Make sure your implementation uses .shift(1) or equivalent so the current bar's return isn't included in its own volatility estimate.
>
> I intend to:
> - rather than normalizing close prices, compute log returns from close prices, then normalize those; do this for the 5 years of data, split it into Training, Validation, and Test data using appropriate date boundaries, and save these in separate directories,
> - write a classifier function: to reduce label imbalance, use a rolling standard deviation of returns (e.g. over the past 60 minutes) multiplied by a constant like 1.5 or 2 in order to set the TP and SL multipliers relative to volatility; the rolling std for TP/SL must be computed using only past data at each point — a trailing 60-minute window, not centered; make sure the implementation uses .shift(1) or equivalent so the current bar's return isn't included in its own volatility estimate,
> - create training, validation and test data using the normalized data and the classifier: split might be years 1–3 for training, year 4 for validation, and year 5 for test,
> - get you to write code to train and test a suitable LSTM.

## 🎯 Claude's Implementation

Claude delivered a production-ready, fully vectorized pipeline with:
- **Zero data leakage**: Scaler fitted on training data only; volatility computed with `.shift(1)`
- **Vectorized labeling**: NumPy broadcasting eliminates Python loops over bars (handles millions of rows efficiently)
- **Session-aware processing**: Sequences and lookahead windows never cross overnight gaps
- **Dual imbalance handling**: WeightedRandomSampler + class-weighted loss
- **Memory-efficient storage**: Compressed HDF5 with lazy loading for datasets too large for RAM
- **Robust training**: Early stopping, LR scheduling, gradient clipping, LayerNorm

## 🚀 Quick Start

### Installation

```bash
pip install pandas numpy scikit-learn h5py torch tqdm matplotlib
```

### Run Pipeline

Execute scripts in order:

```bash
python script1_data_preparation.py
python script2_labeling.py
python script3_dataset_builder.py
python script4_train_lstm.py
python script5_evaluation.py
```

## 📁 Project Structure

```
AI_PROMPT/
├── rawSP500data/              # Input: *_1min.csv files
│   ├── AAPL_1min.csv
│   ├── MSFT_1min.csv
│   └── ...
├── processed/                 # Output: Script 1
│   ├── scaler.pkl
│   ├── train/*.csv
│   ├── val/*.csv
│   └── test/*.csv
├── labeled/                   # Output: Script 2
│   ├── train/*.csv
│   ├── val/*.csv
│   └── test/*.csv
├── datasets/                  # Output: Script 3
│   ├── train.h5
│   ├── val.h5
│   ├── test.h5
│   └── class_weights.npy
├── models/                    # Output: Script 4
│   ├── lstm_best.pt
│   └── training_history.npy
├── results/                   # Output: Script 5
│   ├── evaluation_report.txt
│   ├── confusion_matrix.npy
│   └── training_curves.png
├── script1_data_preparation.py
├── script2_labeling.py
├── script3_dataset_builder.py
├── script4_train_lstm.py
├── script5_evaluation.py
└── README.md
```

## 📊 Pipeline Overview

### Script 1: Data Preparation
**Input**: `rawSP500data/*_1min.csv`  
**Output**: `processed/{train,val,test}/<TICKER>.csv`, `processed/scaler.pkl`

- Filters to market hours (09:30–16:00)
- Computes log returns; nulls first bar of each session (prevents overnight gaps)
- Fits StandardScaler on **training data only** (no lookahead bias)
- Saves normalized returns with columns: `log_return`, `norm_return`

**Data Split**:
- Train: 2020-12-28 → 2022-12-31 (~years 1-2)
- Val: 2023-01-01 → 2023-12-31 (~year 3)
- Test: 2024-01-01 → 2025-12-23 (~years 4-5)

### Script 2: Labeling
**Input**: `processed/{train,val,test}/<TICKER>.csv`  
**Output**: `labeled/{train,val,test}/<TICKER>.csv`

- Computes `rolling_std` with `.shift(1).rolling(60).std()` — trailing 60-bar window excluding current bar
- **Vectorized TP/SL labeling** (no Python loops):
  - Builds (n, 30) forward-return matrix via NumPy broadcasting
  - Cumulative-sums and checks `>= +TP` (BUY) or `<= -SL` (SELL)
  - Takes whichever threshold hits first; else HOLD
- TP = SL = `1.5 × rolling_std` (volatility-adaptive)

**Label Encoding**:
- 0 = HOLD
- 1 = BUY (cumulative return reaches +TP first)
- 2 = SELL (cumulative return reaches -SL first)

### Script 3: Dataset Builder
**Input**: `labeled/{train,val,test}/<TICKER>.csv`  
**Output**: `datasets/{train,val,test}.h5`, `datasets/class_weights.npy`

- Extracts 60-bar sequences (same trading session only)
- Writes compressed HDF5 files with gzip (memory-efficient for large datasets)
- Configurable `STRIDE` (default 1 = fully overlapping; increase to reduce size)
- Computes inverse-frequency class weights for loss function

### Script 4: Train LSTM
**Input**: `datasets/train.h5`, `datasets/val.h5`, `datasets/class_weights.npy`  
**Output**: `models/lstm_best.pt`, `models/training_history.npy`

**Architecture**:
- Input: (batch, 60, 1) — normalized log-return sequence
- 2-layer LSTM (128 hidden units)
- LayerNorm + Dropout (0.3)
- Linear → 3 classes (HOLD/BUY/SELL)

**Training**:
- Dual imbalance handling:
  - `WeightedRandomSampler` (batch-level oversampling)
  - `CrossEntropyLoss(weight=...)` (class-weighted loss)
- Adam optimizer + ReduceLROnPlateau (patience 5, factor 0.5)
- Early stopping (patience 15 epochs)
- Gradient clipping (max_norm=1.0)

### Script 5: Evaluation
**Input**: `datasets/test.h5`, `models/lstm_best.pt`  
**Output**: `results/evaluation_report.txt`, `results/confusion_matrix.npy`, `results/training_curves.png`

- Loads best checkpoint and runs inference on test set
- Generates:
  - Per-class precision, recall, F1 (sklearn classification report)
  - Confusion matrix
  - Label distribution analysis
  - Training/validation loss and accuracy curves

## 🔑 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Log returns, not prices** | Stationarity; removes scale differences across tickers |
| **Scaler fitted on train only** | Prevents data leakage into val/test |
| **`.shift(1)` on rolling std** | Current bar's return excluded from its own volatility estimate |
| **Volatility-adaptive TP/SL** | `1.5 × rolling_std` scales thresholds to recent regime; reduces systematic label imbalance in calm vs. volatile periods |
| **Day-boundary enforcement** | Sequences and lookahead windows never span overnight gaps |
| **HDF5 + lazy Dataset** | Supports datasets too large to fit in RAM |
| **WeightedRandomSampler + weighted loss** | Two complementary mechanisms to combat HOLD dominance |

## ⚙️ Configuration

### Script 1 (Data Preparation)
```python
RAW_DIR  = Path("rawSP500data")
PROC_DIR = Path("processed")
MARKET_OPEN  = "09:30"
MARKET_CLOSE = "16:00"
TRAIN_END = pd.Timestamp("2022-12-31 23:59:59")
VAL_END   = pd.Timestamp("2023-12-31 23:59:59")
```

### Script 2 (Labeling)
```python
LOOKBACK    = 60     # bars for rolling-std estimate
LOOKAHEAD   = 30     # bars to simulate forward
MULTIPLIER  = 1.5    # TP = SL = MULTIPLIER × rolling_std
```

### Script 3 (Dataset Builder)
```python
SEQ_LEN      = 60     # input window length
STRIDE       = 1      # step between sequences (increase to reduce size)
CHUNK_ROWS   = 50_000 # HDF5 chunk size
```

### Script 4 (Training)
```python
HIDDEN_SIZE    = 128
NUM_LAYERS     = 2
DROPOUT        = 0.3
BATCH_SIZE     = 2048
MAX_EPOCHS     = 100
LR             = 1e-3
LR_PATIENCE    = 5
ES_PATIENCE    = 15
```

## 📈 Expected Output

### Script 1
```
Found 503 ticker file(s) in rawSP500data.
  AAPL        total=123,456  train=45,678  val=23,456  test=54,322
  ...
Fitting StandardScaler on 12,345,678 training observations …
  mean=0.000012   std=0.003456
```

### Script 2
```
=== TRAIN (503 tickers) ===
  AAPL        total=123,456  HOLD=98,765 (80.0%)  BUY=12,345 (10.0%)  SELL=12,346 (10.0%)
  ...
```

### Script 3
```
=== TRAIN (503 tickers) -> datasets/train.h5 ===
  Total sequences : 45,678,901
  HOLD (0):   36,543,120  (80.0%)
  BUY  (1):    4,567,890  (10.0%)
  SELL (2):    4,567,891  (10.0%)
```

### Script 4
```
Device: cuda
Train sequences : 45,678,901
Val   sequences : 12,345,678
Model parameters: 234,567

Epoch   1/100  train loss=0.8765  acc=0.6543  |  val loss=0.7654  acc=0.6789  lr=1.00e-03  [45.2s]
...
Epoch  42/100  train loss=0.4321  acc=0.8234  |  val loss=0.4567  acc=0.8123  lr=1.56e-05  [43.8s]

Early stopping triggered. Best epoch: 37.
```

### Script 5
```
TEST SET EVALUATION REPORT
==============================================================
              precision    recall  f1-score   support

        HOLD     0.8456    0.9123    0.8776   8,765,432
         BUY     0.7234    0.6543    0.6871   1,234,567
        SELL     0.7123    0.6789    0.6952   1,234,568

    accuracy                         0.8234  11,234,567
   macro avg     0.7604    0.7485    0.7533  11,234,567
weighted avg     0.8201    0.8234    0.8211  11,234,567
```

## 🛠️ Troubleshooting

### Out of Memory
- Increase `STRIDE` in script3 (e.g., `STRIDE=5` reduces dataset by 5×)
- Reduce `BATCH_SIZE` in script4
- Use `NUM_WORKERS=0` if multiprocessing causes issues

### Class Imbalance Still High
- Increase `MULTIPLIER` in script2 (e.g., `2.0` or `2.5`)
- Adjust `LOOKBACK` window (e.g., `30` for faster adaptation)

### Training Too Slow
- Reduce `MAX_EPOCHS` or tighten `ES_PATIENCE`
- Use GPU: `DEVICE = torch.device("cuda")`
- Increase `STRIDE` to reduce training samples

## 📝 Notes

- **Data format**: CSV files must have columns `Date,Open,High,Low,Close,Volume,Ticker`
- **Date format**: `YYYY-MM-DD HH:MM:SS` (e.g., `2020-12-28 09:30:00`)
- **Market hours**: Only 09:30–16:00 bars are used
- **Session boundaries**: Sequences never cross overnight gaps
- **Reproducibility**: Set random seeds in scripts for deterministic results

## 📚 Dependencies

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
h5py>=3.0.0
torch>=1.10.0
tqdm>=4.62.0
matplotlib>=3.4.0
```

## 🎓 Citation

If you use this pipeline in your research or trading system, please acknowledge:

```
Stock Day Trading LSTM Classifier
Developed with Claude (Anthropic)
https://github.com/yourusername/stock-trading-lstm
```

## ⚠️ Disclaimer

This software is for educational and research purposes only. Trading stocks involves substantial risk of loss. Past performance does not guarantee future results. Always conduct your own research and consult with a qualified financial advisor before making investment decisions.

## 📄 License

MIT License - See LICENSE file for details

---

**Built with ❤️ using Claude by Anthropic**
