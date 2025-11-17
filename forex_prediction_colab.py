# ==============================================================================
# مرحله ۱: نصب کتابخانه‌های مورد نیاز
# کتابخانه‌های yfinance و fredapi برای دریافت داده‌های تکنیکال و فاندامنتال اضافه شده‌اند.
# ==============================================================================
!pip install -q yfinance fredapi pandas numpy matplotlib torch torchvision torchaudio scikit-learn tqdm

# ==============================================================================
# مرحله ۲: وارد کردن بسته‌ها و تنظیمات اولیه
# ==============================================================================
import os
import math
import random
from datetime import datetime, timedelta
from pathlib import Path
from tqdm import tqdm
import yfinance as yf
from fredapi import Fred

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# تنظیمات اولیه برای تکرارپذیری و انتخاب دستگاه
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"کد روی دستگاه زیر اجرا می‌شود: {device}")

# ==============================================================================
# مرحله ۳: دریافت دیتای قیمت از yfinance
# ==============================================================================
print("در حال دریافت دیتای ساعتی EUR/USD از yfinance...")
# برای دریافت داده‌های کافی جهت ادغام با داده‌های اقتصادی، دوره را افزایش می‌دهیم.
df_raw = yf.download(tickers='EURUSD=X', period='5y', interval='1h')
assert not df_raw.empty, "دیتا از yfinance دریافت نشد. اتصال اینترنت یا نماد را بررسی کنید."

df_raw.rename(columns={'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Volume': 'volume'}, inplace=True)
price_df = df_raw.reset_index()
price_df.rename(columns={'index': 'datetime', 'Datetime': 'datetime'}, inplace=True)
# اطمینان از اینکه ستون datetime از نوع timezone-aware است (UTC)
price_df['datetime'] = pd.to_datetime(price_df['datetime'], utc=True)

print(f"تعداد {len(price_df)} کندل ساعتی قیمت دریافت شد.")

# ==============================================================================
# مرحله ۴: دریافت دیتای فاندامنتال از FRED
# !! مهم: شما باید یک کلید API رایگان از وب‌سایت FRED دریافت کرده و در اینجا قرار دهید.
# آدرس دریافت کلید: https://fred.stlouisfed.org/docs/api/api_key.html
# ==============================================================================
FRED_API_KEY = 'YOUR_API_KEY_HERE'  # <<< کلید API خود را اینجا وارد کنید

if FRED_API_KEY == 'YOUR_API_KEY_HERE':
    print("هشدار: لطفاً کلید API خود را برای FRED در کد وارد کنید تا داده‌های فاندامنتال دریافت شوند.")
    funda_df = pd.DataFrame() # اگر کلید وارد نشود، یک دیتافریم خالی می‌سازیم
else:
    try:
        fred = Fred(api_key=FRED_API_KEY)
        # لیستی از شاخص‌های اقتصادی مهم
        # DFF: نرخ بهره فدرال رزرو (روزانه)
        # DTWEXBGS: شاخص دلار آمریکا (روزانه)
        # T10Y2Y: اختلاف بازده اوراق قرضه ۱۰ ساله و ۲ ساله (نشانگر رکود)
        # VIXCLS: شاخص نوسانات (VIX)
        series_ids = {'DFF': 'interest_rate', 'DTWEXBGS': 'dollar_index', 'T10Y2Y': 'yield_spread', 'VIXCLS': 'vix'}

        all_series = []
        start_date = price_df['datetime'].min().strftime('%Y-%m-%d')
        end_date = price_df['datetime'].max().strftime('%Y-%m-%d')

        print(f"در حال دریافت داده‌های اقتصادی از FRED بین {start_date} و {end_date}...")
        for series_id, col_name in series_ids.items():
            data = fred.get_series(series_id, start_date, end_date)
            # داده‌های FRED ممکن است مقادیر NaN داشته باشند؛ آنها را با مقدار قبلی پر می‌کنیم.
            data = data.ffill().bfill()
            all_series.append(data.rename(col_name))

        funda_df = pd.concat(all_series, axis=1).reset_index()
        funda_df.rename(columns={'index': 'datetime'}, inplace=True)
        # اطمینان از اینکه ستون datetime از نوع timezone-aware است (UTC)
        funda_df['datetime'] = pd.to_datetime(funda_df['datetime'], utc=True)
        print("داده‌های فاندامنتال با موفقیت دریافت شد.")
    except Exception as e:
        print(f"خطا در دریافت داده از FRED: {e}")
        print("ادامه کار بدون داده‌های فاندامنتال.")
        funda_df = pd.DataFrame()

# ==============================================================================
# مرحله ۵: ادغام داده‌های قیمت و فاندامنتال
# ==============================================================================
if not funda_df.empty:
    print("در حال ادغام داده‌های قیمت و فاندامنتال...")
    # چون داده‌های اقتصادی معمولاً روزانه هستند، از merge_asof برای اتصال آنها به داده‌های ساعتی قیمت استفاده می‌کنیم.
    # این تابع هر کندل ساعتی را به آخرین داده اقتصادی موجود قبل از آن متصل می‌کند.
    df = pd.merge_asof(
        left=price_df.sort_values('datetime'),
        right=funda_df.sort_values('datetime'),
        on='datetime',
        direction='backward'
    )
    # ممکن است ابتدای دیتا مقادیر NaN داشته باشد؛ آنها را با مقادیر بعدی پر می‌کنیم.
    df.fillna(method='bfill', inplace=True)
    print("ادغام با موفقیت انجام شد.")
else:
    df = price_df # اگر داده فاندامنتال نبود، فقط از داده قیمت استفاده می‌کنیم

# ==============================================================================
# مرحله ۶: مهندسی فیچر - ساخت اندیکاتورهای تکنیکال
# ==============================================================================
def SMA(series, window): return series.rolling(window=window, min_periods=1).mean()
def EMA(series, span): return series.ewm(span=span, adjust=False).mean()
def RSI(series, window=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1/window, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/window, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))
def ATR(df, window=14):
    tr1 = (df['high'] - df['low']).abs()
    tr2 = (df['high'] - df['close'].shift()).abs()
    tr3 = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1/window, adjust=False).mean()

print("در حال محاسبه اندیکاتورهای تکنیکال...")
df['sma_20'] = SMA(df['close'], 20)
df['ema_20'] = EMA(df['close'], 20)
df['rsi_14'] = RSI(df['close'], 14)
df['atr_14'] = ATR(df, 14)

# فیچرهای زمانی
df['hour'] = df['datetime'].dt.hour
df['day_of_week'] = df['datetime'].dt.weekday

print("نمایش چند ردیف آخر دیتا همراه با تمام فیچرها:")
df.tail()

# ==============================================================================
# مرحله ۷: انتخاب فیچرها و نرمال‌سازی
# ==============================================================================
feature_cols = ['open', 'high', 'low', 'close', 'volume', 'sma_20', 'ema_20', 'rsi_14', 'atr_14']
# اگر داده‌های فاندامنتال دریافت شده باشند، آنها را به لیست فیچرها اضافه می‌کنیم.
if not funda_df.empty:
    feature_cols.extend(series_ids.values())

time_cols = ['hour', 'day_of_week']

# حذف ردیف‌هایی که ممکن است به دلیل محاسبات اولیه NaN باشند
df.dropna(inplace=True)
df = df.reset_index(drop=True)

scaler = StandardScaler()
df_scaled_vals = scaler.fit_transform(df[feature_cols])
df_scaled = pd.DataFrame(df_scaled_vals, columns=feature_cols)

# اضافه کردن ستون‌های غیرعددی و کمکی
for c in time_cols: df_scaled[c] = df[c].values
df_scaled['datetime'] = df['datetime'].values
df_scaled['close_raw'] = df['close'].values

print("دیتا با موفقیت نرمال‌سازی شد.")
print("فیچرهای نهایی مورد استفاده:", feature_cols)

# ==============================================================================
# مرحله ۸: ساخت Dataset و DataLoader برای PyTorch
# ==============================================================================
class ForexSeqDataset(Dataset):
    def __init__(self, df, feature_cols, time_cols, seq_len=168, horizon=1):
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.time_cols = time_cols
        self.seq_len = seq_len
        self.horizon = horizon
        self.N = len(df) - seq_len - horizon + 1

    def __len__(self): return max(0, self.N)
    def __getitem__(self, idx):
        s, e = idx, idx + self.seq_len
        input_feats = self.df.loc[s:e-1, self.feature_cols].values.astype(np.float32)
        input_time = self.df.loc[s:e-1, self.time_cols].values.astype(np.float32)
        target_close = self.df.loc[e + self.horizon - 1, 'close_raw']
        current_close = self.df.loc[e-1, 'close_raw']
        target = np.log(target_close / (current_close + 1e-9)).astype(np.float32)
        return {'features': input_feats, 'times': input_time, 'target': target}

SEQ_LEN, HORIZON, BATCH_SIZE = 168, 1, 64
dataset = ForexSeqDataset(df_scaled, feature_cols, time_cols, seq_len=SEQ_LEN, horizon=HORIZON)
train_idx, val_idx = train_test_split(np.arange(len(dataset)), test_size=0.1, shuffle=False)
train_ds, val_ds = torch.utils.data.Subset(dataset, train_idx), torch.utils.data.Subset(dataset, val_idx)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
print(f"تعداد نمونه‌های آموزش: {len(train_ds)}, تعداد نمونه‌های اعتبارسنجی: {len(val_ds)}")

# ==============================================================================
# مرحله ۹: تعریف معماری مدل Transformer
# ==============================================================================
class MultiChannelForexTransformer(nn.Module):
    def __init__(self, feature_dim, time_dim, final_embed=256, n_layers=4, n_heads=4, ff_dim=1024, dropout=0.1):
        super().__init__()
        # کاهش ابعاد برای مدل سبک‌تر و سریع‌تر
        numeric_embed_dim, time_embed_dim = 64, 32

        self.numeric_proj = nn.Linear(feature_dim, numeric_embed_dim)
        self.time_proj = nn.Linear(time_dim, time_embed_dim)

        concat_dim = numeric_embed_dim + time_embed_dim
        self.concat_to_model = nn.Linear(concat_dim, final_embed)

        self.pos_embed = nn.Parameter(torch.randn(SEQ_LEN, final_embed) * 0.01)

        encoder_layer = nn.TransformerEncoderLayer(d_model=final_embed, nhead=n_heads, dim_feedforward=ff_dim, dropout=dropout, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.head = nn.Sequential(nn.LayerNorm(final_embed), nn.Linear(final_embed, 1))

    def forward(self, features, times):
        num_emb = F.gelu(self.numeric_proj(features))
        time_emb = F.gelu(self.time_proj(times))
        x = torch.cat([num_emb, time_emb], dim=-1)
        x = F.gelu(self.concat_to_model(x))
        x += self.pos_embed.unsqueeze(0)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        return self.head(x[:, -1, :]).squeeze(-1)

model = MultiChannelForexTransformer(
    feature_dim=len(feature_cols), time_dim=len(time_cols)
).to(device)
print("معماری مدل با موفقیت ساخته شد.")

# ==============================================================================
# مرحله ۱۰: آموزش مدل
# ==============================================================================
epochs = 10
lr = 5e-4
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=2)
criterion = nn.MSELoss()
save_path = "forex_transformer_best_model.pt"
best_val_loss = float('inf')

print("\nشروع فرآیند آموزش...")
for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0
    for batch in tqdm(train_loader, desc=f"Epoch {epoch} [Train]"):
        optimizer.zero_grad()
        pred = model(batch['features'].to(device), batch['times'].to(device))
        loss = criterion(pred, batch['target'].to(device))
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            pred = model(batch['features'].to(device), batch['times'].to(device))
            val_loss += criterion(pred, batch['target'].to(device)).item()

    train_loss /= len(train_loader)
    val_loss /= len(val_loader)
    print(f"Epoch {epoch} — Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save({'model_state_dict': model.state_dict(), 'scaler': scaler,
                    'feature_cols': feature_cols, 'time_cols': time_cols}, save_path)
        print(f"مدل بهتر ذخیره شد.")

print("آموزش به پایان رسید.")

# ==============================================================================
# مرحله ۱۱: پیش‌بینی کندل آینده
# ==============================================================================
print("\nبارگذاری بهترین مدل برای پیش‌بینی...")
ckpt = torch.load(save_path, map_location=device)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# آماده‌سازی آخرین توالی برای ورودی مدل
last_seq = df_scaled.tail(SEQ_LEN)
feat_seq = torch.tensor(last_seq[feature_cols].values, dtype=torch.float32).unsqueeze(0).to(device)
time_seq = torch.tensor(last_seq[time_cols].values, dtype=torch.float32).unsqueeze(0).to(device)

with torch.no_grad():
    pred_logret = model(feat_seq, time_seq).item()

# تبدیل پیش‌بینی به قیمت
last_candle = df.iloc[-1]
last_close = last_candle['close']
pred_close = np.exp(pred_logret) * last_close

# پیش‌بینی ساده برای سایر مقادیر کندل (OHL)
price_change = pred_close - last_close
pred_open = last_close
pred_high = max(pred_open, pred_close) + last_candle['atr_14'] * 0.1 # تخمین ساده
pred_low = min(pred_open, pred_close) - last_candle['atr_14'] * 0.1 # تخمین ساده

print("\n--- نتیجه پیش‌بینی کندل بعدی ---")
print(f"آخرین کندل Close: {last_close:.5f}")
print(f"پیش‌بینی Open:  {pred_open:.5f}")
print(f"پیش‌بینی High:  {pred_high:.5f}")
print(f"پیش‌بینی Low:   {pred_low:.5f}")
print(f"پیش‌بینی Close: {pred_close:.5f}")
print(f"تغییر قیمت پیش‌بینی‌شده: {price_change:+.5f}")
