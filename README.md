# btc-15m-signal-research
Research project on BTCUSDT 15m: does a big-candle signal or a logistic regression model find a tradable edge? Short answer: no, and here's why.

## Data
- BTCUSDT perpetual futures (Bybit), 15-minute candles
- March 2020 – October 2026, ~231k candles
- Downloaded with `ByBit_DownloadingData.py` (the CSV is not included in this repo)

## Part 1: Big-candle signal (`big_candle_test.py`)
**Idea:** After an unusually big candle, does the price keep moving in the same direction?

**Setup**
- Big candle: True Range > 5 × the previous ATR(12)
- Green big candle → buy, red big candle → sell
- Enter at the next candle's open, exit 15 candles later
- No fees

**Results**

| | Trades | Mean return | p-value |
|---|---|---|---|
| Baseline (all candles) | – | +0.02% | – |
| Buy after green big candle | 491 | +0.12% | 0.095 |
| Sell after red big candle | 525 | −0.16% | 0.059 |

After big candles in either direction, the price tended to rise slightly, which is why the sell side loses. The pattern showed up in both halves of the data. But neither side is significant at 5%, and with ~0.2% fees per round trip, the buy side would lose money too.

**→ No usable edge.**

## Part 2: Logistic regression (`ML_LR.py`)
**Goal:** Predict whether the price reaches **+1%** within the next 16 candles **without touching −1%** at any point.

**Setup**
- 124 normalized features from `indicators.py` (ATR, distance to SMA/EMA, momentum, candle shape, volume ratio, shock), calculated over 15 lengths from 2 to 96 candles
- Time-based split: first 80% train, last 20% test, with a 16-candle gap so training labels can't see into the test period
- Only ~16% of candles are a 1, so accuracy alone is misleading

**Results**
- Accuracy is 84%, the same as always guessing 0. At the default threshold of 0.5, the model almost never predicts 1.
- AUC is 0.64 on train and 0.66 on test → a weak but real signal, and no overfitting
- Lowering the threshold gives more signals:

| Threshold | Signals | Win (precision) | Loss (hit −1%) | Neutral |
|---|---|---|---|---|
| 0.20 | 26,014 | 21% | 26% | 54% |
| 0.30 | 2,290 | 33% | 42% | 25% |
| 0.40 | 188 | 37% | 55% | 7% |

At every threshold, losses outnumber wins. At 0.40 that's roughly −0.18% per trade, before fees.

The more confident the model is, the higher both the win and loss rates get, and the fewer neutral trades there are. This suggests the model mainly detects upcoming **volatility**, not **direction**.

**→ Not profitable, even before fees.**

## What I learned
- Split time series by time, never shuffle, and leave a gap when the labels look into the future
- With imbalanced classes, compare accuracy to the baseline and use AUC
- A good AUC doesn't mean profit: check what actually happens after the signals
- Write down the expectation first, then test it

## Files
| File | Purpose |
|---|---|
| `ByBit_DownloadingData.py` | Downloads the 15m candles from Bybit |
| `indicators.py` | Indicator functions and feature normalization |
| `big_candle_test.py` | Part 1: big-candle signal |
| `ML_LR.py` | Part 2: logistic regression |

## How to run
```bash
pip install pandas numpy scipy matplotlib scikit-learn pybit
python ByBit_DownlaodingData.py   # creates btcusdt_15m.csv
python big_candle_test.py
python ML_LR.py
```
