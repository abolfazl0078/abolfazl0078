"""
پیاده‌سازی 4 الگوی قوی پرایس اکشن (قابل اجرا با yfinance)
الگوها: strong_trend, breakout_pullback, micro_pullback, two_bar_reversal
خروجی: آمار کلی و آمار جداگانه برای هر الگو، CSV معاملات و سیگنال‌ها
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
import warnings
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical


warnings.filterwarnings("ignore", message="YF.download() has changed argument")

# ---------------- پارامترها ----------------
SYMBOL = "EURUSD=X"
INTERVAL = "5m"
LOOKBACK_DAYS = 59
FALLBACK_TO_DAILY = True

EMA_LEN = 20
ATR_LEN = 14

# معیارهای الگو (قابل تیون)
BODY_MIN_RATIO = 0.35
BODY_TO_ATR = 0.9
PULLBACK_RETRACE = 0.5
MICRO_PB_MAX_BARS = 2
MICRO_PB_MAX_RATIO = 0.4

DT_LOOKBACK = 10
RISK_REWARD = 1.5
USE_SWING_SL = True

# ------------------------------------------

def _ensure_intraday_range(interval, start_dt, end_dt):
    if interval in ("1m","2m","5m","15m","30m","60m"):
        earliest = datetime.datetime.now() - datetime.timedelta(days=60)
        if start_dt < earliest:
            start_dt = earliest
    return start_dt, end_dt

def download_data(symbol, interval, start_dt, end_dt, fallback=True):
    start_dt, end_dt = _ensure_intraday_range(interval, start_dt, end_dt)
    print(f"[info] دانلود: {symbol} {interval} {start_dt.date()} → {end_dt.date()}")
    try:
        df = yf.download(symbol, start=start_dt.strftime("%Y-%m-%d"), end=end_dt.strftime("%Y-%m-%d"),
                         interval=interval, progress=False, auto_adjust=False)
    except Exception as e:
        print("[warn] yfinance:", e)
        df = pd.DataFrame()

    if (df is None or df.empty) and fallback and interval != "1d":
        print("[warn] داده intraday خالی؛ تلاش برای 1d فالبک…")
        try:
            df = yf.download(symbol, start=start_dt.strftime("%Y-%m-%d"), end=end_dt.strftime("%Y-%m-%d"),
                             interval="1d", progress=False, auto_adjust=False)
        except Exception as e:
            print("[warn] yfinance daily:", e)
            df = pd.DataFrame()
    if df is None or df.empty:
        raise ValueError("داده‌ای دریافت نشد؛ بازه یا نماد را بررسی کن.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df = df.rename(columns={c: c.lower() for c in df.columns})
    req = {"open","high","low","close"}
    if not req.issubset(df.columns):
        raise ValueError("ستون‌های OHLC موجود نیستند.")
    for c in ["open","high","low","close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open","high","low","close"]).copy()
    return df

def add_indicators(df):
    df = df.copy()
    df["range"] = df["high"] - df["low"]
    df["body"] = (df["close"] - df["open"]).abs()
    df["mid"] = (df["high"] + df["low"]) / 2
    df["ema"] = df["close"].ewm(span=EMA_LEN, adjust=False).mean()
    prev = df["close"].shift(1)
    tr = pd.concat([(df["high"]-df["low"]), (df["high"]-prev).abs(), (df["low"]-prev).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(ATR_LEN, min_periods=1).mean()
    df = df.fillna(method="ffill").fillna(method="bfill")
    return df

# ---------- الگوها (Rule-Based) ----------
def strong_trend_bars(df):
    long = (
        (df["body"] >= BODY_MIN_RATIO * df["range"]) &
        (df["body"] >= BODY_TO_ATR * df["atr"]) &
        (df["close"] > df["open"]) &
        (df["close"] > df["ema"])
    )
    short = (
        (df["body"] >= BODY_MIN_RATIO * df["range"]) &
        (df["body"] >= BODY_TO_ATR * df["atr"]) &
        (df["close"] < df["open"]) &
        (df["close"] < df["ema"])
    )
    return long.fillna(False), short.fillna(False)

def breakout_pullback(df):
    prev_high = df["high"].rolling(DT_LOOKBACK, min_periods=1).max().shift(1)
    prev_low = df["low"].rolling(DT_LOOKBACK, min_periods=1).min().shift(1)
    break_long = (df["close"] > prev_high) & prev_high.notna()
    break_short = (df["close"] < prev_low) & prev_low.notna()
    long_pb = pd.Series(False, index=df.index)
    short_pb = pd.Series(False, index=df.index)
    for i in range(2, len(df)):
        if break_long.iloc[i-2]:
            bo_hi = df["high"].iloc[i-2]; bo_lo = df["low"].iloc[i-2]; bo_rng = max(bo_hi-bo_lo, 1e-12)
            pulled = df["low"].iloc[i-1] <= (bo_lo + PULLBACK_RETRACE * bo_rng)
            confirm = (df["close"].iloc[i] > df["open"].iloc[i]) and (df["close"].iloc[i] > df["ema"].iloc[i])
            long_pb.iloc[i] = bool(pulled and confirm)
        if break_short.iloc[i-2]:
            bo_hi = df["high"].iloc[i-2]; bo_lo = df["low"].iloc[i-2]; bo_rng = max(bo_hi-bo_lo, 1e-12)
            pulled = df["high"].iloc[i-1] >= (bo_hi - PULLBACK_RETRACE * bo_rng)
            confirm = (df["close"].iloc[i] < df["open"].iloc[i]) and (df["close"].iloc[i] < df["ema"].iloc[i])
            short_pb.iloc[i] = bool(pulled and confirm)
    return long_pb.fillna(False), short_pb.fillna(False)

def micro_pullback_continuation(df):
    long_sig = pd.Series(False, index=df.index)
    short_sig = pd.Series(False, index=df.index)
    for i in range(MICRO_PB_MAX_BARS+3, len(df)):
        try:
            trend_ok = (df["close"].iloc[i-3] > df["ema"].iloc[i-3]) and (df["close"].iloc[i-2] > df["ema"].iloc[i-2])
            smalls = True
            for j in range(i-MICRO_PB_MAX_BARS, i):
                if not ((df["close"].iloc[j] < df["open"].iloc[j]) and (df["range"].iloc[j] <= MICRO_PB_MAX_RATIO * df["atr"].iloc[j])):
                    smalls = False
            confirm = (df["close"].iloc[i] > df["open"].iloc[i]) and (df["close"].iloc[i] > df["ema"].iloc[i])
            long_sig.iloc[i] = bool(trend_ok and smalls and confirm)
        except Exception:
            long_sig.iloc[i] = False
        try:
            trend_ok_s = (df["close"].iloc[i-3] < df["ema"].iloc[i-3]) and (df["close"].iloc[i-2] < df["ema"].iloc[i-2])
            smalls_s = True
            for j in range(i-MICRO_PB_MAX_BARS, i):
                if not ((df["close"].iloc[j] > df["open"].iloc[j]) and (df["range"].iloc[j] <= MICRO_PB_MAX_RATIO * df["atr"].iloc[j])):
                    smalls_s = False
            confirm_s = (df["close"].iloc[i] < df["open"].iloc[i]) and (df["close"].iloc[i] < df["ema"].iloc[i])
            short_sig.iloc[i] = bool(trend_ok_s and smalls_s and confirm_s)
        except Exception:
            short_sig.iloc[i] = False
    return long_sig.fillna(False), short_sig.fillna(False)

def two_bar_reversal(df):
    long_sig = pd.Series(False, index=df.index)
    short_sig = pd.Series(False, index=df.index)
    for i in range(1, len(df)):
        prev = df.iloc[i-1]; cur = df.iloc[i]
        try:
            if (prev["close"] < prev["open"]) and (prev["body"] >= BODY_TO_ATR * prev["atr"]):
                if (cur["close"] > cur["open"]) and (cur["close"] > prev["mid"]):
                    long_sig.iloc[i] = True
            if (prev["close"] > prev["open"]) and (prev["body"] >= BODY_TO_ATR * prev["atr"]):
                if (cur["close"] < cur["open"]) and (cur["close"] < prev["mid"]):
                    short_sig.iloc[i] = True
        except Exception:
            pass
    return long_sig.fillna(False), short_sig.fillna(False)

def build_signals(df):
    df = df.copy()
    st_long, st_short = strong_trend_bars(df)
    df["sig_strong_long"], df["sig_strong_short"] = st_long, st_short
    bp_long, bp_short = breakout_pullback(df)
    df["sig_bopb_long"], df["sig_bopb_short"] = bp_long, bp_short
    mpb_long, mpb_short = micro_pullback_continuation(df)
    df["sig_mpb_long"], df["sig_mpb_short"] = mpb_long, mpb_short
    tbr_long, tbr_short = two_bar_reversal(df)
    df["sig_2br_long"], df["sig_2br_short"] = tbr_long, tbr_short
    df["entry_long_by_strong"] = df["sig_strong_long"].astype(bool)
    df["entry_short_by_strong"] = df["sig_strong_short"].astype(bool)
    df["entry_long_by_bopb"] = df["sig_bopb_long"].astype(bool)
    df["entry_short_by_bopb"] = df["sig_bopb_short"].astype(bool)
    df["entry_long_by_mpb"] = df["sig_mpb_long"].astype(bool)
    df["entry_short_by_mpb"] = df["sig_mpb_short"].astype(bool)
    df["entry_long_by_2br"] = df["sig_2br_long"].astype(bool)
    df["entry_short_by_2br"] = df["sig_2br_short"].astype(bool)
    df["entry_long"] = df[["entry_long_by_strong","entry_long_by_bopb","entry_long_by_mpb","entry_long_by_2br"]].any(axis=1)
    df["entry_short"] = df[["entry_short_by_strong","entry_short_by_bopb","entry_short_by_mpb","entry_short_by_2br"]].any(axis=1)
    return df

def backtest(df):
    trades, pos = [], None
    for i in range(len(df)):
        idx, row = df.index[i], df.iloc[i]
        if pos is None:
            if row["entry_long"]:
                entry = float(row["close"])
                sl = float(row["low"])
                risk = entry - sl
                if risk <= 0 or np.isnan(risk): continue
                pos = {"side":"long", "entry_time":idx, "entry_price":entry, "sl":sl, "tp":entry + RISK_REWARD * risk}
            elif row["entry_short"]:
                entry = float(row["close"])
                sl = float(row["high"])
                risk = sl - entry
                if risk <= 0 or np.isnan(risk): continue
                pos = {"side":"short", "entry_time":idx, "entry_price":entry, "sl":sl, "tp":entry - RISK_REWARD * risk}
        else:
            hi, lo, exit_p = float(row["high"]), float(row["low"]), None
            if pos["side"] == "long":
                if lo <= pos["sl"]: exit_p = pos["sl"]
                elif hi >= pos["tp"]: exit_p = pos["tp"]
            else:
                if hi >= pos["sl"]: exit_p = pos["sl"]
                elif lo <= pos["tp"]: exit_p = pos["tp"]
            if exit_p is not None:
                res = (exit_p - pos["entry_price"]) if pos["side"] == "long" else (pos["entry_price"] - exit_p)
                trades.append({**pos, "exit_time":idx, "exit_price":exit_p, "result":res})
                pos = None
    if pos:
        last = float(df["close"].iloc[-1])
        res = (last - pos["entry_price"]) if pos["side"] == "long" else (pos["entry_price"] - last)
        trades.append({**pos, "exit_time":df.index[-1], "exit_price":last, "result":res})
    return pd.DataFrame(trades)

def pattern_stats(trades_df):
    # ... (omitted for brevity as it's part of the old logic)
    pass

def plot_equity(trades_df):
    # ... (omitted for brevity as it's part of the old logic)
    pass

# ---------- Deep Learning Functions ----------
def create_dl_labels(df, future_bars=15, atr_threshold_multiplier=1.5):
    labels = np.zeros(len(df))
    highs, lows, closes, atrs = df['high'].values, df['low'].values, df['close'].values, df['atr'].values
    for i in range(len(df) - future_bars):
        entry_price, threshold = closes[i], atrs[i] * atr_threshold_multiplier
        if threshold <= 0 or np.isnan(threshold): continue
        up_target, down_target = entry_price + threshold, entry_price - threshold
        for j in range(1, future_bars + 1):
            future_high, future_low = highs[i+j], lows[i+j]
            hit_up, hit_down = future_high >= up_target, future_low <= down_target
            if hit_up and hit_down: labels[i] = 0; break
            elif hit_up: labels[i] = 1; break
            elif hit_down: labels[i] = 2; break
    return pd.Series(labels, index=df.index, dtype=int)

def create_dl_features_and_labels(df, lookback_window=30, future_bars=15, train_split_ratio=0.8):
    feature_cols = ['close', 'open', 'high', 'low', 'ema', 'atr', 'body', 'range']
    df['label'] = create_dl_labels(df, future_bars=future_bars)
    split_index = int(len(df) * train_split_ratio)
    train_df, test_df = df.iloc[:split_index].copy(), df.iloc[split_index:].copy()
    scaler = MinMaxScaler()
    train_df.loc[:, feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df.loc[:, feature_cols] = scaler.transform(test_df[feature_cols])
    def create_sequences(features_df, labels_series, lookback):
        X, y = [], []
        feature_vals, label_vals = features_df[feature_cols].values, labels_series.values
        for i in range(lookback, len(features_df)):
            X.append(feature_vals[i-lookback:i, :])
            y.append(label_vals[i])
        return np.array(X), np.array(y)
    X_train, y_train = create_sequences(train_df, train_df['label'], lookback_window)
    X_test, y_test = create_sequences(test_df, test_df['label'], lookback_window)
    y_train_cat, y_test_cat = to_categorical(y_train, 3), to_categorical(y_test, 3)
    print(f"[info] Data prepared: X_train {X_train.shape}, y_train {y_train_cat.shape}, X_test {X_test.shape}, y_test {y_test_cat.shape}")
    return X_train, y_train_cat, X_test, y_test_cat, scaler, test_df.index[lookback_window:]

def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=input_shape), Dropout(0.2),
        LSTM(50, return_sequences=False), Dropout(0.2),
        Dense(25, activation='relu'), Dense(3, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    return model

def backtest_dl(df, predictions, test_indices):
    signals = pd.Series(np.nan, index=df.index)
    valid_indices = [idx for idx in test_indices if idx in df.index]
    signals.loc[valid_indices] = predictions
    trades, pos = [], None
    for i in range(len(df)):
        if df.index[i] not in valid_indices: continue
        row, signal = df.iloc[i], signals.loc[df.index[i]]
        if pd.isna(signal): continue
        if pos:
            hi, lo, exit_p = float(row["high"]), float(row["low"]), None
            if pos["side"] == "long":
                if lo <= pos["sl"]: exit_p = pos["sl"]
                elif hi >= pos["tp"]: exit_p = pos["tp"]
            else:
                if hi >= pos["sl"]: exit_p = pos["sl"]
                elif lo <= pos["tp"]: exit_p = pos["tp"]
            if exit_p:
                res = (exit_p - pos["entry_price"]) if pos["side"] == "long" else (pos["entry_price"] - exit_p)
                trades.append({**pos, "exit_time":df.index[i], "exit_price":exit_p, "result":res})
                pos = None
        if not pos:
            if signal == 1: # Buy
                entry, risk = float(row["close"]), float(row["atr"])
                if risk > 0 and not np.isnan(risk):
                    pos = {"side":"long", "entry_time":df.index[i], "entry_price":entry, "sl":entry - risk, "tp":entry + RISK_REWARD * risk}
            elif signal == 2: # Sell
                entry, risk = float(row["close"]), float(row["atr"])
                if risk > 0 and not np.isnan(risk):
                    pos = {"side":"short", "entry_time":df.index[i], "entry_price":entry, "sl":entry + risk, "tp":entry - RISK_REWARD * risk}
    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df = trades_df.sort_values("exit_time").reset_index(drop=True)
    return trades_df

# ---------------- اجرای اصلی ----------------
if __name__ == "__main__":
    print("--- Starting Deep Learning Pipeline ---")
    end_dt = datetime.datetime.now()
    start_dt = end_dt - datetime.timedelta(days=LOOKBACK_DAYS)
    df = download_data(SYMBOL, INTERVAL, start_dt, end_dt, fallback=FALLBACK_TO_DAILY)
    df = add_indicators(df)

    LOOKBACK_WINDOW, FUTURE_BARS = 45, 20
    X_train, y_train, X_test, y_test, scaler, test_indices = create_dl_features_and_labels(
        df, lookback_window=LOOKBACK_WINDOW, future_bars=FUTURE_BARS)

    if len(X_train) == 0 or len(X_test) == 0:
        print("[error] Not enough data for training/testing.")
    else:
        model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        print("\n[info] Starting model training...")
        history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test), verbose=1)
        print("[info] Model training complete.")

        print("\n[info] Evaluating model performance on test data...")
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"Test Data -> Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy'); plt.legend()
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss'); plt.legend()
        plt.tight_layout()
        plt.savefig("training_history.png")
        print("[info] Saved training history plot to training_history.png")

        print("\n[info] Backtesting DL model predictions...")
        predictions = np.argmax(model.predict(X_test), axis=1)

        dl_trades = backtest_dl(df, predictions, test_indices)

        if not dl_trades.empty:
            print(f"DL Strategy Trades: {len(dl_trades)}")
            print(f"DL Strategy Total P&L: {dl_trades['result'].sum():.6f}")
            print(f"DL Strategy Win Rate: {(dl_trades['result'] > 0).mean():.2%}")

            dl_trades["cum_result"] = dl_trades["result"].cumsum()
            plt.figure(figsize=(10, 5))
            plt.plot(dl_trades["exit_time"], dl_trades["cum_result"], marker='o', linestyle='-')
            plt.title("Deep Learning Strategy Equity Curve")
            plt.xlabel("Exit Time"); plt.ylabel("Cumulative P&L")
            plt.grid(True)
            plt.savefig("dl_equity_curve.png")
            print("[info] Saved DL equity curve to dl_equity_curve.png")
        else:
            print("[info] No trades were generated by the DL strategy.")
