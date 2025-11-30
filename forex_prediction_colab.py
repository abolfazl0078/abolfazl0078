# -*- coding: utf-8 -*-
"""
HCL Pipeline for Colab - Optimized for HistData Format
"""

# Install dependencies required for Google Colab
import os
try:
    import yfinance
    import pyarrow
except ImportError:
    print("Installing required libraries: yfinance, pyarrow")
    os.system('pip install yfinance pyarrow')
import json
import argparse
from datetime import timedelta
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import joblib

# Try optional torch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

# ---------------------------
# 1. SETUP & CONFIG
# ---------------------------

# تنظیمات مسیرها (مخصوص گوگل کولب)
# فایل‌های خود را در پوشه 'histdata' در صفحه اصلی گوگل درایو خود آپلود کنید.
BASE_DRIVE_PATH = '.'
OUTPUT_FOLDER = os.path.join(BASE_DRIVE_PATH, 'output')

# نگاشت عدد به حروف (برای تبدیل قیمت به کلمات)
DIGIT_TO_LETTER = {'0':'j','1':'a','2':'b','3':'c','4':'d','5':'e','6':'f','7':'g','8':'h','9':'i'}

# ---------------------------
# 2. DATA PROCESSING FUNCTIONS
# ---------------------------

def letterize_price(price, decimals=5):
    """تبدیل قیمت عددی به رشته حروفی"""
    s = f"{float(price):.{decimals}f}"
    if '.' not in s: return s
    parts = s.split('.')
    int_part = ''.join(DIGIT_TO_LETTER.get(ch, ch) for ch in parts[0])
    dec_part = ''.join(DIGIT_TO_LETTER.get(ch, ch) for ch in parts[1])
    return f"{int_part}.{dec_part}"

def trend_token(open_p, close_p):
    return 'u' if close_p > open_p else ('d' if close_p < open_p else 'n')

def body_size_token(o, h, l, c):
    body = abs(c - o)
    rng = (h - l) if (h - l) > 0 else 1e-8
    r = body / rng
    if r > 0.66: return 'l'
    elif r > 0.33: return 'm'
    else: return 's'

def volume_token(vol, vol_median):
    # جلوگیری از خطا اگر ولوم همه صفر باشد
    if vol_median == 0: return 'v0'

    if vol > vol_median * 2: return 'v4'
    elif vol > vol_median * 1.2: return 'v3'
    elif vol > vol_median * 0.6: return 'v2'
    else: return 'v1'

def minute_to_hcl_row(op, hi, lo, cl, vol, vol_median, global_min, global_max):
    """ساخت یک جمله HCL برای یک کندل دقیقه‌ای"""
    op_s = letterize_price(op); cl_s = letterize_price(cl)
    hi_s = letterize_price(hi); lo_s = letterize_price(lo)

    # محاسبه موقعیت نسبی سایه‌ها
    range_span = global_max - global_min
    if range_span == 0: range_span = 1e-8

    upper_zone = global_max - (range_span * 0.33)
    lower_zone = global_min + (range_span * 0.33)

    shadow_hi = 'shh' if hi >= global_max - 1e-12 else ('shm' if hi > upper_zone else 'shl')
    shadow_lo = 'lsh' if lo <= global_min + 1e-12 else ('lsm' if lo < lower_zone else 'lsl')

    sem = [
        trend_token(op, cl),
        body_size_token(op, hi, lo, cl),
        shadow_hi,
        shadow_lo,
        volume_token(vol, vol_median)
    ]
    return f"OP={op_s} CL={cl_s} HI={hi_s} LO={lo_s} || SEM={'_'.join(sem)}"

from datetime import datetime, timedelta
import time

def fetch_yfinance_data(ticker, start_date, end_date, interval='1m'):
    """
    Fetch data from yfinance in chunks and cache it.
    """
    import yfinance as yf

    cache_dir = "data_cache"
    os.makedirs(cache_dir, exist_ok=True)

    filename = f"{ticker}_{start_date}_{end_date}_{interval}.parquet".replace(" ", "_").replace(":", "-")
    cache_path = os.path.join(cache_dir, filename)

    if os.path.exists(cache_path):
        print(f"Loading cached data from {cache_path}")
        return pd.read_parquet(cache_path)

    print(f"Downloading data for {ticker} from {start_date} to {end_date} with interval {interval}")

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)

    all_dfs = []
    current_start = start_dt

    while current_start < end_dt:
        chunk_end = current_start + timedelta(days=7)
        if chunk_end > end_dt:
            chunk_end = end_dt

        print(f"  Fetching chunk: {current_start.date()} to {chunk_end.date()}")

        df_chunk = yf.download(ticker, start=current_start, end=chunk_end, interval=interval)

        if not df_chunk.empty:
            all_dfs.append(df_chunk)

        current_start = chunk_end
        time.sleep(1) # Be nice to the API

    if not all_dfs:
        raise ValueError("No data fetched. Check ticker, dates, and interval.")

    df = pd.concat(all_dfs)

    # Clean column names robustly, handling potential tuples
    new_cols = []
    for col in df.columns:
        if isinstance(col, tuple):
            # For MultiIndex, take the first part (e.g., 'Open' from ('Open', 'EURUSD=X'))
            new_cols.append(col[0].lower().replace(' ', '_'))
        else:
            new_cols.append(str(col).lower().replace(' ', '_'))
    df.columns = new_cols

    df.to_parquet(cache_path)
    print(f"Data cached to {cache_path}")

    return df

def build_h1_samples(min_df):
    """
    تبدیل داده‌های دقیقه‌ای به نمونه‌های H1
    10 دقیقه اول + 10 دقیقه آخر هر ساعت
    """
    hours = sorted(set(min_df.index.floor('h'))) # تغییر 'H' به 'h' برای سازگاری با ورژن جدید پانداز
    samples = []

    print(f"تعداد کل ساعت‌های موجود برای پردازش: {len(hours)}")

    for h in hours:
        start = h
        end = start + timedelta(hours=1)
        # انتخاب داده‌های یک ساعت
        window = min_df.loc[start : end - timedelta(seconds=1)]

        # اگر دیتای کافی در این ساعت نیست (مثلا کمتر از 50 دقیقه)، رد کن
        if len(window) < 55:
            continue

        first10 = window.iloc[:10]
        last10  = window.iloc[-10:] # استفاده از -10 برای اطمینان از گرفتن 10 تای آخر واقعی

        vol_median = window['volume'].median()
        global_min = window['low'].min()
        global_max = window['high'].max()

        seq = []

        # ساخت بخش متنی (NLP)
        # 10 دقیقه اول
        for i in range(len(first10)):
            row = first10.iloc[i]
            s = minute_to_hcl_row(row.open, row.high, row.low, row.close, row.volume, vol_median, global_min, global_max)
            seq.append(f"MIN{i:02d}:{s}")

        # 10 دقیقه آخر (نام‌گذاری 50 تا 59)
        for i in range(len(last10)):
            row = last10.iloc[i]
            idx = 50 + i
            s = minute_to_hcl_row(row.open, row.high, row.low, row.close, row.volume, vol_median, global_min, global_max)
            seq.append(f"MIN{idx:02d}:{s}")

        # ساخت بخش عددی (Features) برای مدل
        def get_feats(block):
            op = block.open.values; hi = block.high.values; lo = block.low.values; cl = block.close.values; v = block.volume.values
            # جلوگیری از تقسیم بر صفر
            safe_op = np.where(op!=0, op, 1e-8)
            ret = (cl - op) / safe_op
            rng = (hi - lo) / safe_op
            # شکل دهی: [open, high, low, close, vol, ret, rng]
            return np.vstack([op, hi, lo, cl, v, ret, rng]).T.flatten()

        X = np.concatenate([get_feats(first10), get_feats(last10)]).astype(float)

        # برچسب‌ها (Target)
        h1_open = window.iloc[0]['open']
        h1_close = window.iloc[-1]['close']
        h1_dir = 1 if h1_close > h1_open else (0 if h1_close < h1_open else 2) # 1=Up, 0=Down, 2=Neutral

        samples.append({
            'h1_start': str(start),
            'hcl_sequence': seq,
            'X': X,
            'y_close': h1_close,
            'y_dir': h1_dir
        })

    return samples

# ---------------------------
# 3. TRAINING & EXECUTION
# ---------------------------

def run_pipeline(ticker, start_date, end_date, model_type='rf', epochs=10):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # 2. Load Data from yfinance
    try:
        min_df = fetch_yfinance_data(ticker, start_date, end_date, interval='1m')
    except Exception as e:
        print(f"خطا در خواندن فایل: {e}")
        return

    print(f"تعداد ردیف‌های خام: {len(min_df)}")

    # 3. Build Samples
    print("در حال ساخت نمونه‌های H1 (ممکن است زمان‌بر باشد)...")
    samples = build_h1_samples(min_df)

    if not samples:
        print("هیچ نمونه کاملی یافت نشد. لطفا فایل دیتای بزرگتری استفاده کنید.")
        return

    print(f"تعداد نمونه‌های آموزشی تولید شده: {len(samples)}")

    # تبدیل به آرایه
    X = np.stack([s['X'] for s in samples])
    y_close = np.array([s['y_close'] for s in samples])
    y_dir = np.array([s['y_dir'] for s in samples])

    # ذخیره خروجی متنی (برای بررسی)
    hcl_data = []
    for s in samples:
        hcl_data.append({
            'time': s['h1_start'],
            'sequence': ' '.join(s['hcl_sequence']),
            'target': s['y_dir']
        })
    pd.DataFrame(hcl_data).to_csv(os.path.join(OUTPUT_FOLDER, 'processed_data.csv'), index=False)
    print("دیتای پردازش شده متنی در درایو ذخیره شد.")

    # 4. Train Model
    print(f"شروع آموزش مدل ({model_type})...")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_dir, test_size=0.2, random_state=42)

    if model_type == 'rf':
        clf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"RandomForest Accuracy: {acc:.4f}")

        # ذخیره مدل
        model_path = os.path.join(OUTPUT_FOLDER, 'rf_model_eurusd.joblib')
        joblib.dump({'model': clf, 'scaler': scaler}, model_path)
        print(f"مدل در مسیر زیر ذخیره شد: {model_path}")

    elif model_type == 'torch' and TORCH_AVAILABLE:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        # تبدیل به تنسور
        Xt_train = torch.FloatTensor(X_train).to(device)
        yt_train = torch.LongTensor(y_train).to(device)

        model = nn.Sequential(
            nn.Linear(Xt_train.shape[1], 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 3) # 3 classes: Down, Up, Neutral
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        model.train()
        for ep in range(epochs):
            optimizer.zero_grad()
            out = model(Xt_train)
            loss = criterion(out, yt_train)
            loss.backward()
            optimizer.step()
            if ep % 5 == 0:
                print(f"Epoch {ep}: Loss {loss.item():.4f}")

        # ذخیره مدل
        torch_path = os.path.join(OUTPUT_FOLDER, 'torch_mlp_eurusd.pth')
        torch.save(model.state_dict(), torch_path)
        print(f"مدل PyTorch ذخیره شد در: {torch_path}")

# ---------------------------
# MAIN EXECUTION BLOCK
# ---------------------------

if __name__ == "__main__":

    print("--- شروع عملیات ---")

    # Define the parameters for data fetching
    # yfinance 1-minute data is only available for the last 30 days.
    TICKER = "EURUSD=X"
    END_DATE = datetime.now()
    START_DATE = END_DATE - timedelta(days=29)

    # Format dates as strings
    start_date_str = START_DATE.strftime('%Y-%m-%d')
    end_date_str = END_DATE.strftime('%Y-%m-%d')

    run_pipeline(TICKER, start_date_str, end_date_str, model_type='rf', epochs=20)
