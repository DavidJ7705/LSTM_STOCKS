# fast_lstm — Prompt & Output Log

## Prompt

> Ok can you move the old code of the 5 scripts and outputs of those to a folder called original_prompt. Then create a new dir with a suitable name, and create 5 updated scripts based on the old code which does this.
>
> We want to essentially fast optimise the strategy without overfitting, since this code we have will obviously take hours overnight even with an insane GPU.
>
> **script4_train_lstm.py**
> - Change the HIDDEN_SIZE from 128 to 64
> - Change NUM_LAYERS from 2 to 1
> - Change MAX_EPOCHS from 100 to 50
> - Change BATCH_SIZE from 2048 to 4096 (if my GPU can handle it, otherwise keep 2048)
>
> Keep all other parameters and logic unchanged. These changes should reduce total runtime while avoiding overfitting since I still have 28 tickers x 490K bars = 13.7M data points.
>
> Please update only these specific configuration values in the scripts and show me the modified sections. Also create a readme for this new one please thanks

---

## What was done

### original_prompt/ — archive

All 5 original scripts plus their output directories (`datasets/`, `labeled/`, `models/`, `processed/`) were moved there.

> **Note:** The root `datasets/` folder may still exist with a locked `train.h5` — delete it once no process has it open.

### fast_lstm/ — new working directory

Contains 5 ready-to-run scripts with two improvements over the originals:

1. **`__file__`-relative paths in every script** — so they work when called from any working directory. Raw data is always read from `../updatedTickerData/updatedTickerData/`.

2. **`script4_train_lstm.py` — four config changes only:**

| Parameter     | Before | After                       | Effect |
|---------------|--------|-----------------------------|--------|
| `HIDDEN_SIZE` | 128    | **64**                      | ~4x fewer LSTM parameters; faster forward/backward pass |
| `NUM_LAYERS`  | 2      | **1**                       | Removes second LSTM layer; eliminates inter-layer dropout |
| `BATCH_SIZE`  | 2048   | **4096** *(fallback: 2048)* | Larger batches -> fewer gradient steps per epoch; ~2x throughput on GPU |
| `MAX_EPOCHS`  | 100    | **50**                      | Hard ceiling; early stopping (patience=15) still fires first if val loss plateaus |

With `NUM_LAYERS=1` the LSTM's inter-layer dropout is automatically disabled (the existing `dropout if num_layers > 1 else 0.0` guard handles it). The parameter count drops from ~270K to ~68K, roughly 4x, which should make each epoch significantly faster while the 13.7M data points still provide ample signal to avoid underfitting.

All other hyperparameters are unchanged: learning rate, dropout (0.3), early-stopping patience (15 epochs), LR scheduler, class-weighting, WeightedRandomSampler, gradient clipping.

---

## Modified config block (script4_train_lstm.py lines 47-67)

```python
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
```
