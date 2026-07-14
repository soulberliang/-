from flask import Flask, render_template, request
import yfinance as yf
import numpy as np
import pandas as pd
import joblib
import os

app = Flask(__name__)

# =========================
# 1. 加载模型
# =========================
model = joblib.load("model.pkl")


# =========================
# 2. 获取股票数据
# =========================
def get_stock_data(ticker):
    df = yf.download(ticker, start="2020-01-01")

    # 关键修复：去掉 MultiIndex 列
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    return df


# =========================
# 3. 特征工程
# =========================
def create_features(df):
    df["Close_lag1"] = df["Close"].shift(1)
    df["Close_lag2"] = df["Close"].shift(2)
    df["Close_lag3"] = df["Close"].shift(3)

    df["MA5"] = df["Close"].rolling(5).mean()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()

    df = df.dropna()

    features = ["Close_lag1", "Close_lag2", "Close_lag3",
                "MA5", "MA10", "MA20", "Volume"]

    return df, features


# =========================
# 4. 路由页面
# =========================
@app.route("/")
def login():
    return render_template("login.html")

@app.route("/home")
def home():
    return render_template("index.html")


# =========================
# 5. 预测逻辑与数据输出
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    ticker = request.form.get("ticker")
    days = int(request.form.get("days", 1))

    if not ticker:
        return "No ticker provided"

    # 1. 获取数据
    df = get_stock_data(ticker)

    # 2. 特征工程
    df, features = create_features(df)

    # 3. 递归预测
    future_predictions = []
    df_future = df.copy()

    for i in range(days):
        last_row = df_future.iloc[-1]

        # 构造下一天特征
        new_features = {
            "Close_lag1": last_row["Close"],
            "Close_lag2": last_row["Close_lag1"],
            "Close_lag3": last_row["Close_lag2"],
            "MA5": df_future["Close"].tail(5).mean(),
            "MA10": df_future["Close"].tail(10).mean(),
            "MA20": df_future["Close"].tail(20).mean(),
            "Volume": last_row["Volume"]
        }

        X_future = pd.DataFrame([new_features])[features].astype(float)

        # 预测
        pred_close = model.predict(X_future)[0]
        future_predictions.append(pred_close)

        # 把预测加入 dataframe
        new_row = {
            "Date": last_row["Date"] + pd.Timedelta(days=1),
            "Close": pred_close,
            "Volume": last_row["Volume"],
            "Close_lag1": new_features["Close_lag1"],
            "Close_lag2": new_features["Close_lag2"],
            "Close_lag3": new_features["Close_lag3"],
            "MA5": new_features["MA5"],
            "MA10": new_features["MA10"],
            "MA20": new_features["MA20"],
        }
        df_future = pd.concat([df_future, pd.DataFrame([new_row])], ignore_index=True)

    # ==========================================
    # ⭐ 核心修改：数据提取与格式化（替换 matplotlib）
    # ==========================================
    # 提取最后 60 天的历史数据
    df_hist = df.tail(60)
    hist_dates = df_hist["Date"].dt.strftime('%Y-%m-%d').tolist()
    hist_prices = [round(float(x), 2) for x in df_hist["Close"].tolist()]

    # 生成预测日期的字符串列表
    last_date = df["Date"].iloc[-1]
    future_dates_pd = pd.date_range(start=last_date, periods=days + 1, freq="B")[1:]
    future_dates = future_dates_pd.strftime('%Y-%m-%d').tolist()
    pred_prices = [round(float(x), 2) for x in future_predictions]

    return render_template(
        "result.html",
        ticker=ticker,
        days=days,
        price=round(pred_prices[-1], 2),
        # 将处理好的数据打包发送至前端
        hist_dates=hist_dates,
        hist_prices=hist_prices,
        future_dates=future_dates,
        pred_prices=pred_prices
    )

if __name__ == "__main__":
    app.run(debug=True)