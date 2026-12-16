'''
ML_LR.py: Logistic regression on BTCUSDT 15m

Background:
Big-candle signal found no usable edge. The returns were too
small even before fees, and with fees there would be no positive return.

Goal:
Train a logistic regression model that predicts whether the price reaches
+1% within the next 16 candles without touching -1% at any point in
those 16 candles.

Expectation:
I don't expect the model to find a significant edge. It only learns from
price data and a few indicators. Since logistic regression is a simple
model, I expect it to perform similarly on training and test data.
'''

import pandas as pd
import indicators as indi
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

# Data
df = pd.read_csv("btcusdt_15m.csv", sep=",")
df["startTime"] = pd.to_datetime(df["startTime"].astype("int64"), unit="ms", utc=True)
values=[2,3,5,7,10,11,12,14,15,16,17,20,21,32,96]

# Indicators
df = indi.build_Indicators_norm(df, values)
print(df.head())
print(len(df))
df = df.dropna()
print(len(df))
print(df.columns)

# Target
n = 16
dd = df["low"].rolling(n).min().shift(-n)  / df["close"] - 1   # max. Drawdown
ru = df["high"].rolling(n).max().shift(-n) / df["close"] - 1   # max. Run-up

cond_1 = (dd >= -0.01) & (ru >= 0.01)

# 1 => +1% reached without touching -1%; 0 => otherwise
df["target"] = cond_1.astype(int)
df.loc[dd.isna() | ru.isna(), "target"] = pd.NA
df["target"] = df["target"].astype("Int64")

# Features
data = df.dropna(subset=["target"])
raw = ["startTime", "open", "high", "low", "close", "volume", "turnover"]
X = data.drop(columns=raw + ["target"], errors="ignore")
y = data["target"].astype(int)
print(X.shape)
print(y.shape)

# Split by time (no shuffling)
split = int(len(data) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split+n:]
y_train, y_test = y.iloc[:split], y.iloc[split+n:]

# Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
proba_train = model.predict_proba(X_train)[:, 1]

print(model.score(X_test, y_test))
print(y_test.value_counts(normalize=True))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))

# Overfitting check: train and test AUC should be close
print("train AUC:", round(roc_auc_score(y_train, proba_train), 3))
print("test AUC: ", round(roc_auc_score(y_test, proba), 3))

# Win / loss / neutral per threshold
for t in [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]:
    sig = proba >= t
    n_sig = sig.sum()
    if n_sig == 0:
        print(f"threshold {t}: no signals")
        continue
    win  = y_test[sig].mean()
    loss = (dd.loc[X_test.index[sig]] < -0.01).mean()
    print(f"threshold {t}: {n_sig} signals, win/precision {win:.2f}, loss {loss:.2f}, neutral {1-win-loss:.2f}")

'''
Result:
At the default threshold of 0.5, the model still predicts almost only 0.
However, it has a real but weak signal (test AUC ~0.66), and train and
test AUC are close (0.64 vs 0.66), so it does not overfit.
At every threshold tested, the loss rate is higher than the win rate,
so the model is not profitable even before fees.
'''