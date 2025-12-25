import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import RobustScaler
import matplotlib.pyplot as plt

# ==========================================
# ۱. تنظیمات دستگاه و بارگذاری
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ اجرا روی: {device}")

MACRO_FILE = 'economic_data_all_series (1).csv'
HOURLY_FILE = 'eurusd_clean.csv'

def load_and_process():
    df_h = pd.read_csv(HOURLY_FILE, nrows=20000)
    df_h['Datetime'] = pd.to_datetime(df_h['Datetime'])
    df_h.sort_values('Datetime', inplace=True)

    df_m = pd.read_csv(MACRO_FILE)
    df_m['date'] = pd.to_datetime(df_m['date'])

    df = pd.merge_asof(df_h, df_m, left_on='Datetime', right_on='date', direction='backward')
    df.set_index('Datetime', inplace=True)

    # ویژگی‌های سشن
    df['Hour'] = df.index.hour
    df['is_asia'] = ((df['Hour'] >= 0) & (df['Hour'] < 9)).astype(float)
    df['is_london'] = ((df['Hour'] >= 8) & (df['Hour'] < 17)).astype(float)
    df['is_ny'] = ((df['Hour'] >= 13) & (df['Hour'] < 22)).astype(float)

    # سطوح S/R
    df['prev_day_high'] = df['High'].resample('D').max().shift(1).reindex(df.index, method='ffill')
    df['prev_day_low'] = df['Low'].resample('D').min().shift(1).reindex(df.index, method='ffill')

    # تارگت‌ها (۳ ساعت بعد)
    df['target_dir'] = (df['Close'].shift(-3) > df['Close']).astype(float)
    df['target_mag'] = (np.abs(df['Close'].shift(-3) - df['Close']) / df['Close']) * 100
    df['next_return'] = df['Close'].pct_change(3).shift(-3) # بازده واقعی برای بک‌تست

    df.ffill(inplace=True)
    df.dropna(inplace=True)
    return df

# ==========================================
# ۲. مدل و دیتاست
# ==========================================
class FinancialDataset(Dataset):
    def __init__(self, x, y_dir, y_mag, returns, window=24):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y_dir = torch.tensor(y_dir, dtype=torch.float32)
        self.y_mag = torch.tensor(y_mag, dtype=torch.float32)
        self.returns = torch.tensor(returns, dtype=torch.float32)
        self.window = window

    def __len__(self): return len(self.x) - self.window
    def __getitem__(self, idx):
        return self.x[idx:idx+self.window], self.y_dir[idx+self.window], self.y_mag[idx+self.window], self.returns[idx+self.window]

class MarketTransformer(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=8):
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoding = nn.Parameter(torch.zeros(1, 100, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.dir_head = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
        self.mag_head = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        x = self.embedding(x) + self.pos_encoding[:, :x.size(1), :]
        x = self.transformer(x)
        last = x[:, -1, :]
        return self.dir_head(last).squeeze(), self.mag_head(last).squeeze()

# ==========================================
# ۳. آموزش مدل
# ==========================================
df = load_and_process()
feature_cols = [c for c in df.columns if 'target' not in c and 'next_return' not in c and 'date' not in c]
scaler = RobustScaler()
scaled_features = scaler.fit_transform(df[feature_cols])

full_dataset = FinancialDataset(scaled_features, df['target_dir'].values, df['target_mag'].values, df['next_return'].values)
train_size = int(len(full_dataset) * 0.8)
test_size = len(full_dataset) - train_size
train_ds, test_ds = torch.utils.data.random_split(full_dataset, [train_size, test_size])

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=1, shuffle=False) # برای بک‌تست تک‌تک جلو می‌رویم

model = MarketTransformer(input_dim=len(feature_cols)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion_dir = nn.BCELoss()
criterion_mag = nn.MSELoss()

print("🚀 شروع آموزش...")
for epoch in range(2):
    model.train()
    for x_b, y_d, y_m, _ in train_loader:
        x_b, y_d, y_m = x_b.to(device), y_d.to(device), y_m.to(device)
        optimizer.zero_grad()
        p_d, p_m = model(x_b)
        loss = criterion_dir(p_d, y_d) + (criterion_mag(p_m, y_m) * 5)
        loss.backward()
        optimizer.step()

# ==========================================
# ۴. بخش بک‌تست (Backtesting Module)
# ==========================================
print("\n📊 در حال اجرای بک‌تست روی داده‌های تست...")
model.eval()
equity_curve = [1.0] # شروع با ۱ واحد پولی
signals = []
actual_returns = []
costs = 0.0001 # فرض spread و کمیسیون (۱ پیپ)

with torch.no_grad():
    for x_b, y_d, y_m, ret in test_loader:
        x_b = x_b.to(device)
        p_dir, p_mag = model(x_b)

        # استراتژی: اگر احتمال جهت > 0.6 و قدرت حرکت > 0.05% باشد وارد شو
        if p_dir.item() > 0.6 and p_mag.item() > 0.05:
            trade_return = ret.item() - costs # Buy
            equity_curve.append(equity_curve[-1] * (1 + trade_return))
            signals.append(1)
        elif p_dir.item() < 0.4 and p_mag.item() > 0.05:
            trade_return = -ret.item() - costs # Sell
            equity_curve.append(equity_curve[-1] * (1 + trade_return))
            signals.append(-1)
        else:
            signals.append(0) # عدم ورود
            equity_curve.append(equity_curve[-1])

# ==========================================
# ۵. تحلیل نتایج و رسم نمودار
# ==========================================


final_return = (equity_curve[-1] - 1) * 100
win_rate = len([s for s in signals if s != 0]) # تعداد کل معاملات

print(f"--- نتیجه بک‌تست ---")
print(f"بازده نهایی: {final_return:.2f}%")
print(f"تعداد کل سیگنال‌های صادر شده: {win_rate}")

plt.figure(figsize=(12, 6))
plt.plot(equity_curve, label='Equity Curve (Growth)', color='green')
plt.title("Backtesting Results: Multi-Modal Transformer Strategy")
plt.xlabel("Trade Number")
plt.ylabel("Account Value")
plt.grid(True)
plt.legend()
plt.savefig('equity_curve.png')