import pandas as pd 
import numpy as np

# True Range (TR)
def TrueRange(df):
    prev_close = df["close"].shift(1)
    df["TR"] = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return df
# Average True Range (ATR)
def calculate_ATR(df, length):
    df[f"ATR_{length}_SMA"] = df["TR"].rolling(window=length).mean()
    df[f"ATR_{length}_EMA"] = df["TR"].ewm(alpha=1/length, adjust=False, min_periods=length).mean()
    return df
# TR/ATR
def shock(df, length):
    df[f"shock_ATR_{length}"] = df["TR"]/df[f"ATR_{length}_EMA"].shift(1)
    return df
# TR/ATR >3 it begins counting
def shock_extra(df, length):
    df[f"shock_extra_ATR_{length}"] = (df["TR"]/df[f"ATR_{length}_EMA"].shift(1)-3).clip(lower=0)
    return df
# SMA
def sma(df, length):
    df[f"SMA_{length}"] = df['close'].rolling(window=length).mean()
    return df
# EMA
def ema(df, length):
    df[f"EMA_{length}"] = df['close'].ewm(span=length, adjust=False, min_periods=length).mean()
    return df
# momentum
def momentum(df, length):
    df[f"Abs_Momentum_{length}"]=df['close']-df['close'].shift(length)
    df[f"Rate_of_Change_{length}"]=df[f"Abs_Momentum_{length}"]/df['close'].shift(length)
    return df
# candle range
def candle_range(df):
    df['range']=df['high']-df['low']
    df['range_norm']=df['range']/df['close']
    return df
# body ratio
def body_ratio(df):
    df['body_ratio']=(df['close']-df['open']).abs()/(df['high']-df['low'])
    return df
# close-in-range
def cir(df):
    df['CIR']=(df['close']-df['low'])/(df['high']-df['low'])
    return df
# volume ratio
def vol_ratio(df, length):
    df[f"vol_ratio_{length}"]=df["volume"] / df["volume"].shift(1).rolling(length).mean()
    return df

# Function to develop all Indicators at once
def Indicators_without_length(df):
    TrueRange(df)
    candle_range(df)
    body_ratio(df)
    cir(df)
    return df
def Indicators(df, length):
    calculate_ATR(df, length)
    shock(df, length)
    shock_extra(df, length)
    sma(df, length)
    ema(df, length)
    momentum(df, length)
    vol_ratio(df, length)
    return df

# Function to get all Indicators (and Normalized)
def build_Indicators_norm(df, values): #values=[2,3,5,7,10,11,12,14,15,16,17,20,21,32,96]
    Indicators_without_length(df)
    for i in values:
        Indicators(df, i)
        df[f"ATR_{i}_SMA"] = df[f"ATR_{i}_SMA"] / df["close"]
        df[f"ATR_{i}_EMA"] = df[f"ATR_{i}_EMA"] / df["close"]
        df[f"SMA_{i}"] = np.log(df["close"] / df[f"SMA_{i}"])
        df[f"EMA_{i}"] = np.log(df["close"] / df[f"EMA_{i}"])
        df[f"vol_ratio_{i}"] = np.log(df[f"vol_ratio_{i}"].replace(0, np.nan))
        df = df.copy()
    df["TR"] = df["TR"] / df["close"]
    df = df.drop(columns=["range"] + [f"Abs_Momentum_{i}" for i in values])
    df = df.replace([np.inf, -np.inf], np.nan)
    return df
