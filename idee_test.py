import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
from scipy import stats
import indicators as indi


df = pd.read_csv("btcusdt_15m.csv", sep=",")
df["startTime"] = pd.to_datetime(df["startTime"].astype("int64"), unit="ms", utc=True)

#Variables
length = 12
multiple = 5
holding_time = 15

#Adding Indicators
indi.Indicators_without_length(df)
indi.Indicators(df, length)

# Signal
def add_signal(df, multiple, length):
    big_range = df[f"shock_ATR_{length}"] > multiple

    df[f"signal_{multiple}"] = np.select(
        [big_range & (df["close"] > df["open"]),
         big_range & (df["close"] < df["open"])],
        ["buy", "sell"],
        default="none",
    )
    return df

df = add_signal(df, multiple, length)

def getReturn(df, multiple, holding_time):
    out = df.copy()
    entry = out["open"].shift(-1)
    exit_ = out["open"].shift(-(holding_time + 1))
    out["return"] = exit_ / entry - 1
    out["closeTime"] = out["startTime"].shift(-(holding_time + 1))

    sig = out[f"signal_{multiple}"]
    db = out[sig == "buy"].dropna(subset=["return"]).copy()
    ds = out[sig == "sell"].dropna(subset=["return"]).copy()
    ds["return"] = -ds["return"]
    return ds, db

ds,db = getReturn(df, multiple, holding_time)
print(f"Buy Signals: {len(db)}")
print(f"Mean Buy return: {db["return"].mean()}")
print(f"Sell Signals: {len(ds)}")
print(f"Mean Sell return: {ds["return"].mean()}")

half = len(df) // 2
for name, part in [("1st half", df.iloc[:half]), ("2nd half", df.iloc[half:])]:
    s, b = getReturn(part, multiple, holding_time)
    print(name, "Buy:", len(b), round(b["return"].mean(), 4),
          "| Sell:", len(s), round(s["return"].mean(), 4))

fwd = df["open"].shift(-(holding_time + 1)) / df["open"].shift(-1) - 1
print(f"Baseline mean return: {fwd.mean()}")
print(stats.ttest_1samp(db["return"], 0))
print(stats.ttest_1samp(ds["return"], 0))

plt.figure(1)
plt.hist(ds["return"], bins=100)
plt.title("Sell Signal Return")

plt.figure(2)
plt.hist(db["return"], bins=100)
plt.title("Buy Signal Return")

plt.show()

'''
Big-candle signal, BTCUSDT 15m, Mar 2020 – Oct 2026 (TR > 5x ATR(12), hold 15 candles, no fees)

- Baseline:  +0.02%
- Buy:  N = 491, +0.12% (p = 0.095)
- Sell: N = 525, -0.16% for the short (p = 0.059)

After big candles in either direction the price tended to rise slightly,
and this showed up in both halves of the data. But neither side is
statistically significant at 5%, and with typical fees of ~0.2% per round
trip (not included in the code) the buy side would also lose money.

Conclusion: no usable edge.

Next: a logistic regression model, mainly to learn how to build and
evaluate an ML model and to check for overfitting.
'''