# ============== 0. نصب نیازمندی‌ها ============
import os
os.system("pip install -q pandas numpy scikit-learn")

# ============== 1. تنظیمات اولیه ============
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import re
from datetime import datetime

# مسیر فایل ورودی
INPUT_CSV = "/tmp/file_attachments/xauusd/DAT_ASCII_XAUUSD_M1_2024.csv"

# ============== 2. خواندن و پاک‌سازی دیتا (HistData) =============
pattern = re.compile(r"^(\d{8}\s+\d{6});([\d\.]+);([\d\.]+);([\d\.]+);([\d\.]+);(\d+)")
rows = []
if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"Input CSV not found at {INPUT_CSV}.")

with open(INPUT_CSV, "r", errors="ignore") as f:
    for ln in f:
        ln = ln.strip()
        if not ln: continue
        m = pattern.match(ln)
        if m:
            dt_s, o, h, l, c, vol = m.groups()
            try:
                dt = datetime.strptime(dt_s, "%Y%m%d %H%M%S")
                iso = dt.isoformat(sep=" ")
            except:
                iso = dt_s
            rows.append({"datetime": iso, "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": int(vol)})
        else:
            continue

df = pd.DataFrame(rows)
print("Parsed rows:", len(df))

# ============== 3. مهندسی ویژگی و ایجاد هدف ============
# محاسبه میانگین‌های متحرک
df['sma5'] = df['close'].rolling(window=5).mean()
df['sma10'] = df['close'].rolling(window=10).mean()

# حذف سطرهای با مقادیر NaN
df.dropna(inplace=True)

# ایجاد متغیر هدف (1 برای صعودی، 0 برای نزولی)
df['target'] = (df['close'].shift(-1) > df['close']).astype(int)

# حذف آخرین سطر که هدف آن NaN است
df = df[:-1]

# ============== 4. آموزش مدل RandomForest ============
features = ['open', 'high', 'low', 'close', 'volume', 'sma5', 'sma10']
X = df[features]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

print("Model accuracy:", model.score(X_test, y_test))

# ============== 5. پیش‌بینی ۱۰ کندل آینده ============
last_row = df[features].iloc[-1:].copy()
predictions = []

for _ in range(10):
    # پیش‌بینی جهت کندل بعدی
    prediction = model.predict(last_row)[0]
    predictions.append(prediction)

    # آپدیت last_row برای پیش‌بینی بعدی (فرض ساده: قیمت بسته شدن کمی تغییر می‌کند)
    last_close = last_row['close'].iloc[0]
    if prediction == 1:
        new_close = last_close * 1.0001
    else:
        new_close = last_close * 0.9999

    # ایجاد سطر جدید بر اساس قیمت بسته شدن جدید
    new_row_values = last_row.values[0]
    new_row_values[3] = new_close  # Update close price

    # تبدیل به دیتافریم برای آپدیت میانگین‌های متحرک
    new_df_row = pd.DataFrame([new_row_values], columns=features)

    # محاسبه مجدد sma
    temp_df = pd.concat([df[features].iloc[-9:], new_df_row], ignore_index=True)
    new_sma5 = temp_df['close'].rolling(window=5).mean().iloc[-1]
    new_sma10 = temp_df['close'].rolling(window=10).mean().iloc[-1]

    new_df_row['sma5'] = new_sma5
    new_df_row['sma10'] = new_sma10

    last_row = new_df_row

print("\n--- Predicted Direction for the Next 10 Candles ---")
for i, pred in enumerate(predictions):
    direction = "UP" if pred == 1 else "DOWN"
    print(f"Candle {i+1}: {direction}")
