import yfinance as yf
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def fetch_yahoo_forex_data(symbol: str = "BTCUSD=X", interval: str = "5m", start: str | None = None, end: str | None = None) -> pd.DataFrame:
    data = yf.download(tickers=symbol, interval=interval, start=start, end=end)
    data.reset_index(inplace=True)
    if "Datetime" in data.columns:
        data.rename(columns={"Datetime": "timestamp"}, inplace=True)
    if data.empty:
        raise ValueError(f"No data fetched from Yahoo Finance for {symbol}. Please check the symbol, interval, or time period.")
    return data[["timestamp", "Close", "High", "Low", "Open", "Volume"]].rename(columns={"Close": "price"})


def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, MinMaxScaler]:
    df = df.copy()
    df.fillna(method="ffill", inplace=True)
    df["price_change_pct"] = df["price"].pct_change().fillna(0)
    df = df[["price", "price_change_pct"]]
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df)
    return scaled_data, scaler


