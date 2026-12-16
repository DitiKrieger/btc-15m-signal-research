'''
Downloading 15min BTCUSDT futures perpetual data, via Kline Endpoint
'''

import time
import pandas as pd
from pybit.unified_trading import HTTP

session = HTTP(testnet=False)

start1 = 1585526400000   # 30.03.2020 00:00 UTC
end1   = 1793401200000   # 30.10.2026 23:00 UTC
UI     = 900_000         # 15 min in ms
STEP   = 1000 * UI       # 1000 Kerzen pro Anfrage

def GetMarketPriceData(startTime):
    return session.get_kline(
        category="linear",
        symbol="BTCUSDT",
        interval=15,
        start=startTime,
        end=startTime + STEP - 1,
        limit=1000,
    )

all_rows = []
for i in range((end1 - start1) // STEP + 1):
    data = GetMarketPriceData(start1 + i * STEP)["result"]["list"]
    all_rows.extend(data)
    time.sleep(0.1)

df = pd.DataFrame(all_rows, columns=["startTime", "open", "high", "low", "close", "volume", "turnover"])
df = df.astype(float).drop_duplicates("startTime").sort_values("startTime")
df = df[df["startTime"] <= end1]
df.to_csv("btcusdt_15m.csv", index=False)
