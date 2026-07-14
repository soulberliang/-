import yfinance as yf
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression

print("Downloading stock data...")

stocks = ["AAPL","MSFT","GOOG","AMZN","TSLA"]

data = yf.download(
    tickers=stocks,
    start="2019-01-01",
    end="2024-01-01",
    group_by="ticker"
)

# ========= 整理数据 =========
df_list = []
for stock in stocks:
    temp = data[stock].copy()
    temp["Ticker"] = stock
    temp["Date"] = temp.index
    df_list.append(temp)

df = pd.concat(df_list).reset_index(drop=True)
df = df.sort_values(["Ticker","Date"])

print("Creating features...")

# ========= 特征工程 =========
df["Close_lag1"] = df.groupby("Ticker")["Close"].shift(1)
df["Close_lag2"] = df.groupby("Ticker")["Close"].shift(2)
df["Close_lag3"] = df.groupby("Ticker")["Close"].shift(3)

df["MA5"]  = df.groupby("Ticker")["Close"].rolling(5).mean().reset_index(0,drop=True)
df["MA10"] = df.groupby("Ticker")["Close"].rolling(10).mean().reset_index(0,drop=True)
df["MA20"] = df.groupby("Ticker")["Close"].rolling(20).mean().reset_index(0,drop=True)

# ========= 预测目标 =========
df["Target_1d"]  = df.groupby("Ticker")["Close"].shift(-1)

df = df.dropna().reset_index(drop=True)

features = ["Close_lag1","Close_lag2","Close_lag3","MA5","MA10","MA20","Volume"]
X = df[features]
y = df["Target_1d"]

print("Training Linear Regression model...")

model = LinearRegression()
model.fit(X, y)

# ========= 保存模型 =========
joblib.dump(model, "model.pkl")
joblib.dump(features, "features.pkl")

print("MODEL TRAINED & SAVED SUCCESSFULLY")