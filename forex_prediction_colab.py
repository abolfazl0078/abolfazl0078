# ===============================
# Full project: MiniGPT Multi-TF Multi-Head (Colab-ready)
# Author: Assistant (adapted for EURUSD)
# Paste entire cell into Google Colab and run.
# ===============================

# ---------- 0) Installs (Colab) ----------
# در محیط‌هایی مانند Google Colab، این خط را از کامنت خارج کنید تا نیازمندی‌ها نصب شوند
# !pip install --quiet yfinance scikit-learn torch torchvision pyarrow --upgrade

# ---------- 1) Imports & Settings ----------
import os, math, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm

# reproducibility
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ---------- 2) Download data from yfinance ----------
# Symbol for EURUSD on Yahoo
PAIR = "EURUSD=X"

# Note: yfinance has limitations on how much historical fine-grained data it returns.
# Periods used here are conservative; adjust as needed.

# ---------- 2.1) Caching a داده‌ها ----------
# برای جلوگیری از دانلود مکرر، داده‌ها را در یک فایل محلی ذخیره می‌کنیم
DATA_CACHE_DIR = Path("data_cache")
DATA_CACHE_DIR.mkdir(exist_ok=True)
data_files = {
    "1d": DATA_CACHE_DIR / "df_1d.parquet",
    "1h": DATA_CACHE_DIR / "df_1h.parquet",
    "30m": DATA_CACHE_DIR / "df_30m.parquet",
    "5m": DATA_CACHE_DIR / "df_5m.parquet",
}

# اگر فایل کش وجود داشته باشد آن را می‌خواند، در غیر این صورت دانلود می‌کند
if all(f.exists() for f in data_files.values()):
    print("در حال خواندن داده‌ها از کش...")
    df_1d = pd.read_parquet(data_files["1d"])
    df_1h = pd.read_parquet(data_files["1h"])
    df_30m = pd.read_parquet(data_files["30m"])
    df_5m = pd.read_parquet(data_files["5m"])
else:
    print("در حال دانلود داده‌ها...")
    df_1d = yf.download(PAIR, interval="1d", period="5y", progress=False)
    df_1h = yf.download(PAIR, interval="60m", period="730d", progress=False)
    df_30m = yf.download(PAIR, interval="30m", period="60d", progress=False) # دوره زمانی به مقدار مجاز ۶۰ روز تغییر یافت
    df_5m = yf.download(PAIR, interval="5m", period="60d", progress=False)
    # ذخیره داده‌ها در کش
    df_1d.to_parquet(data_files["1d"])
    df_1h.to_parquet(data_files["1h"])
    df_30m.to_parquet(data_files["30m"])
    df_5m.to_parquet(data_files["5m"])

print("Lengths:", len(df_5m), len(df_30m), len(df_1h), len(df_1d))

# بررسی موفقیت‌آمیز بودن دانلود داده‌ها
for name, df in {"1d": df_1d, "1h": df_1h, "30m": df_30m, "5m": df_5m}.items():
    if df.empty:
        raise ValueError(f"دیتافریم '{name}' پس از دانلود خالی است. لطفاً پارامترهای دانلود را بررسی کنید.")

# ---------- 3) Data Processing Functions ----------
def normalize_cols(df, prefix):
    """
    ابتدا ستون‌های چندسطحی yfinance را به یک سطح تبدیل کرده و سپس نام آن‌ها را نرمال‌سازی می‌کند.
    برای مثال: ('Close', 'EURUSD=X') -> '1d_close'
    """
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # سطح اول نام ستون‌ها (مانند 'Open', 'Close') را نگه می‌داریم
        df.columns = df.columns.get_level_values(0)

    # تمام نام‌ها را به حروف کوچک تبدیل می‌کنیم
    df.columns = df.columns.str.lower()
    # پیشوند تایم‌فریم را اضافه می‌کنیم
    df = df.add_prefix(f"{prefix}_")
    return df

def process_dataframe(df, prefix):
    """
    یک دیتافریم خام از yfinance را گرفته، نام ستون‌ها را نرمال‌سازی کرده و ایندکس تاریخ را به ستون 'timestamp' تبدیل می‌کند.
    """
    # ابتدا نام ستون‌ها را نرمال‌سازی می‌کنیم
    df = normalize_cols(df, prefix)

    # سپس ایندکس تاریخ را به یک ستون تبدیل می‌کنیم
    df = df.reset_index()

    # نام ستون تاریخ جدید (معمولاً 'Date' یا 'Datetime') را به 'timestamp' تغییر می‌دهیم
    rename_map = {}
    for col_name in ['Date', 'Datetime', 'index']:
        if col_name in df.columns:
            rename_map[col_name] = 'timestamp'
            break

    if not rename_map:
        raise ValueError(f"ستون تاریخ در دیتافریم {prefix} پیدا نشد. ستون‌های موجود: {df.columns}")

    df = df.rename(columns=rename_map)

    # اطمینان از اینکه ستون 'timestamp' از نوع datetime و بدون timezone است
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.tz_localize(None)
    return df

# ---------- 4) Process DataFrames ----------
df_1d = process_dataframe(df_1d, "1d")
df_1h = process_dataframe(df_1h, "1h")
df_30m = process_dataframe(df_30m, "30m")
df_5m = process_dataframe(df_5m, "5m")

# ستون 'timestamp' را به عنوان ایندکس برای هم‌ترازی داده‌ها تنظیم می‌کنیم
for d in [df_1d, df_1h, df_30m, df_5m]:
    d.set_index("timestamp", inplace=True)

# ---------- 5) Align all to 5m timestamps (nearest) ----------
# Use 5m index as base; ensure it's sorted and unique
df_5m = df_5m[~df_5m.index.duplicated(keep='first')].sort_index()
df_30m = df_30m[~df_30m.index.duplicated(keep='first')].sort_index()
df_1h = df_1h[~df_1h.index.duplicated(keep='first')].sort_index()
df_1d = df_1d[~df_1d.index.duplicated(keep='first')].sort_index()

# Reindex 30m/1h/1d to 5m index using nearest available (method='nearest')
df_combined = pd.concat([
    df_5m,
    df_30m.reindex(df_5m.index, method="nearest"),
    df_1h.reindex(df_5m.index, method="nearest"),
    df_1d.reindex(df_5m.index, method="nearest"),
], axis=1)

# drop rows with missing; optional: forward/backfill rather than drop
df_combined.dropna(inplace=True)
print("Combined shape:", df_combined.shape)
print(df_combined.tail())

# ---------- 6) Compute candle-derived features per timeframe ----------
# We'll compute ret (log return), body, high_low_range, vol(log1p)
def add_features_block(df, prefix):
    df = df.copy()
    o = f"{prefix}_open"; h = f"{prefix}_high"; l = f"{prefix}_low"; c = f"{prefix}_close"; v = f"{prefix}_volume"
    # create safe columns if missing
    for col in [o,h,l,c,v]:
        if col not in df.columns:
            df[col] = 0.0
    # log return
    df[f"{prefix}_ret"] = np.log(df[c]).diff().fillna(0.0)
    # body normalized
    df[f"{prefix}_body"] = (df[c] - df[o]) / (df[o].replace(0, np.nan)).fillna(1e-9)
    # high-low range normalized
    df[f"{prefix}_range"] = (df[h] - df[l]) / (df[o].replace(0, np.nan)).fillna(1e-9)
    # volume transformed
    df[f"{prefix}_volt"] = np.log1p(df[v].fillna(0.0))
    return df

# apply to combined df (works because prefixes present)
for prefix in ["5m","30m","1h","1d"]:
    df_combined = add_features_block(df_combined, prefix)

# keep only the features we'll quantize per timeframe
features_per_tf = {
    "5m": [f"5m_ret", f"5m_body", f"5m_range", f"5m_volt"],
    "30m": [f"30m_ret", f"30m_body", f"30m_range", f"30m_volt"],
    "1h": [f"1h_ret", f"1h_body", f"1h_range", f"1h_volt"],
    "1d": [f"1d_ret", f"1d_body", f"1d_range", f"1d_volt"],
}

# ---------- 7) Fit KBinsDiscretizer (quantizers) ----------
# We'll fit one discretizer per feature across the whole dataset (can be per-tf too)
n_bins_price = 256
n_bins_vol = 64

discretizers = {}
# price-like features use n_bins_price, vol uses n_bins_vol
for prefix, feats in features_per_tf.items():
    for feat in feats:
        if "volt" in feat:
            n_bins = n_bins_vol
        else:
            n_bins = n_bins_price
        # fit discretizer if not yet fit for this feature name (we can share across timeframes)
        if feat not in discretizers:
            arr = df_combined[feat].dropna().values.reshape(-1,1)
            if len(arr) < n_bins:
                # fallback to fewer bins
                n_bins_fit = max(2, min(50, len(arr)//2))
            else:
                n_bins_fit = n_bins
            kd = KBinsDiscretizer(n_bins=n_bins_fit, encode='ordinal', strategy='quantile')
            kd.fit(arr)
            discretizers[feat] = kd

print("Discretizers fitted for features:", list(discretizers.keys())[:8])

# ---------- 8) Build vocabulary mapping (token id ranges) ----------
SPECIAL = {"BOS":0, "SEP":1, "TF_5m":2, "TF_30m":3, "TF_1h":4, "TF_1d":5}
token_id = max(SPECIAL.values()) + 1
TOKEN_MAP = {"special": SPECIAL, "tf": {}}

for tf in ["5m","30m","1h","1d"]:
    TOKEN_MAP["tf"][tf] = {}
    for feat in features_per_tf[tf]:
        bins = discretizers[feat].n_bins
        TOKEN_MAP["tf"][tf][feat] = (token_id, token_id + bins - 1)
        token_id += bins

VOCAB_SIZE = token_id
print("Vocab size:", VOCAB_SIZE)

# helper to map value->token
def value_to_token(feat, val):
    kd = discretizers[feat]
    arr = np.array([[val]])
    idx = int(kd.transform(arr)[0,0])
    rng = TOKEN_MAP["tf"][feat.split("_")[0]][feat]
    tok = rng[0] + max(0, min(rng[1]-rng[0], idx))
    return int(tok)

# ---------- 9) Build sequences & Dataset ----------
# We'll create samples aligned on 5m base index.
# For each sample we take past LEN_{tf} candles per timeframe, and label = tokens of next candle for each tf.

LEN = {"5m":128, "30m":64, "1h":48, "1d":30}
CANDLE_FEATS = ["ret","body","range","volt"] # order must match token map

# prepare per-timeframe arrays for quick lookup
tf_dfs = {
    "5m": df_combined[[f"5m_{c}" for c in ["open","high","low","close","volume"]]+features_per_tf["5m"]],
    "30m": df_combined[[f"30m_{c}" for c in ["open","high","low","close","volume"]]+features_per_tf["30m"]],
    "1h": df_combined[[f"1h_{c}" for c in ["open","high","low","close","volume"]]+features_per_tf["1h"]],
    "1d": df_combined[[f"1d_{c}" for c in ["open","high","low","close","volume"]]+features_per_tf["1d"]],
}

# convenience function: for a given tf dataframe and index timestamp t, find last index <= t
def last_index_at_or_before(df, t):
    # df index is timestamp
    pos = df.index.searchsorted(t, side='right') - 1
    return pos if pos >= 0 else None

# build sample index list
base_idx = tf_dfs["5m"].index # timestamps aligned to 5m
samples = []

for i in range(max(LEN.values()), len(base_idx)-1):
    t = base_idx[i]
    idxs = {}
    ok = True
    for tf, dft in tf_dfs.items():
        pos = last_index_at_or_before(dft, t)
        if pos is None or pos - LEN[tf] + 1 < 0:
            ok = False; break
        idxs[tf] = pos
    if not ok: continue
    # targets: find next candle for each timeframe (first index with timestamp > t)
    targets = {}
    for tf, dft in tf_dfs.items():
        pos_next = dft.index.searchsorted(t, side='right')
        if pos_next >= len(dft):
            ok=False; break
        targets[tf] = pos_next
    if not ok: continue
    samples.append((i, idxs, targets))

print("Num samples:", len(samples))

# dataset
class MultiTFDataset(Dataset):
    def __init__(self, samples, tf_dfs, LEN, TOKEN_MAP, CANDLE_FEATS):
        self.samples = samples
        self.tf_dfs = tf_dfs
        self.LEN = LEN
        self.TOKEN_MAP = TOKEN_MAP
        self.CANDLE_FEATS = CANDLE_FEATS

    def __len__(self): return len(self.samples)

    def encode_candle(self, tf, row):
        # row is a Series representing features + raw OHLCV; use features_per_tf keys
        toks = []
        for feat in self.CANDLE_FEATS:
            featname = f"{tf}_{feat}"
            val = row[featname]
            tok = value_to_token(featname, val)
            toks.append(tok)
        return toks

    def build_seq(self, idxs):
        """
        ساخت دنباله ورودی برای مدل با ترکیب داده‌های تایم‌فریم‌های مختلف.
        هر تایم‌فریم با یک توکن ویژه شروع شده و کندل‌های آن به دنباله اضافه می‌شوند.
        """
        seq = [SPECIAL["BOS"]] # شروع دنباله با توکن "شروع جمله"
        order = [("5m","TF_5m"),("30m","TF_30m"),("1h","TF_1h"),("1d","TF_1d")]
        for tf, tf_tag in order:
            seq.append(SPECIAL[tf_tag]) # افزودن توکن تایم‌فریم
            dft = self.tf_dfs[tf]
            start_pos = idxs[tf] - self.LEN[tf] + 1
            # افزودن کندل‌های گذشته برای این تایم‌فریم
            for p in range(start_pos, idxs[tf] + 1):
                row = dft.iloc[p]
                seq.extend(self.encode_candle(tf, row))
            seq.append(SPECIAL["SEP"]) # پایان بخش این تایم‌فریم
        return seq

    def __getitem__(self, i):
        base_i, idxs, targets = self.samples[i]
        seq = self.build_seq(idxs)
        # labels: for each tf, encode next candle tokens (list len == len(CANDLE_FEATS))
        labels = {}
        for tf, pos_next in targets.items():
            row = self.tf_dfs[tf].iloc[pos_next]
            labels[tf] = self.encode_candle(tf, row)
        return torch.tensor(seq, dtype=torch.long), labels

dataset = MultiTFDataset(samples, tf_dfs, LEN, TOKEN_MAP, CANDLE_FEATS)

# train/val split
train_idx, val_idx = train_test_split(list(range(len(dataset))), test_size=0.2, random_state=SEED)
from torch.utils.data import Subset
train_ds = Subset(dataset, train_idx)
val_ds = Subset(dataset, val_idx)

def collate_fn(batch):
    seqs = [b[0] for b in batch]
    labels = [b[1] for b in batch]
    maxlen = max([s.shape[0] for s in seqs])
    padded = torch.zeros((len(seqs), maxlen), dtype=torch.long)
    for i,s in enumerate(seqs):
        padded[i,:s.shape[0]] = s
    return padded, labels

BATCH = 4 # کاهش اندازه بچ برای جلوگیری از خطای کمبود حافظه
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, collate_fn=collate_fn)

# ---------- 10) Model: MiniGPT causal + multi-head ----------
def causal_mask(sz):
    return torch.triu(torch.ones(sz, sz), diagonal=1).bool().to(DEVICE)

class MiniGPT_MultiHead(nn.Module):
    def __init__(self, vocab_size, block_size, n_layers=6, n_heads=8, emb_dim=256, dropout=0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(block_size, emb_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=n_heads, dim_feedforward=emb_dim*4, dropout=dropout, activation='gelu', batch_first=False)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(emb_dim)
        # heads: for each timeframe predict len(CANDLE_FEATS) tokens (each feat has its own vocab size)
        feat_vocab = {}
        for tf in ["5m","30m","1h","1d"]:
            feat_vocab[tf] = {}
            for feat in CANDLE_FEATS:
                rng = TOKEN_MAP["tf"][tf][f"{tf}_{feat}"]
                feat_vocab[tf][feat] = rng[1] - rng[0] + 1
        self.heads = nn.ModuleDict()
        for tf in ["5m","30m","1h","1d"]:
            inner = nn.ModuleDict()
            for feat in CANDLE_FEATS:
                inner[feat] = nn.Linear(emb_dim, feat_vocab[tf][feat])
            self.heads[tf] = inner
        self.block_size = block_size
        self.emb_dim = emb_dim

    def forward(self, idx):
        # idx: (B, T)
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError("Sequence too long for model.block_size")
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)
        x = x.permute(1,0,2) # (T,B,E) for transformer encoder
        mask = causal_mask(T)
        x = self.transformer(x, mask=mask) # (T,B,E)
        x = x.permute(1,0,2) # (B,T,E)
        last = x[:, -1, :] # (B,E)
        outs = {}
        for tf, headdict in self.heads.items():
            outs[tf] = {}
            for feat, lin in headdict.items():
                outs[tf][feat] = lin(last) # logits (B, feat_vocab)
        return outs

# Choose block_size conservatively
# محاسبه‌ی دقیق حداکثر طول دنباله برای تعیین اندازه بلاک مدل
# این کار از خطای `index out of range` در لایه Embedding جلوگیری می‌کند
MAX_SEQ_LEN = 1 + sum(LEN[tf] * len(CANDLE_FEATS) + 2 for tf in LEN)
BLOCK = MAX_SEQ_LEN + 16 # افزودن یک بافر کوچک برای اطمینان
model = MiniGPT_MultiHead(vocab_size=VOCAB_SIZE, block_size=BLOCK, n_layers=4, n_heads=8, emb_dim=192, dropout=0.1).to(DEVICE)
print("Model params:", sum(p.numel() for p in model.parameters())/1e6, "M")

# ---------- 11) Training setup ----------
optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
ce = nn.CrossEntropyLoss()

def labels_to_tensors(labels_list):
    """
    لیست دیکشنری‌های لیبل‌ها را به یک دیکشنری از تنسورها تبدیل می‌کند.
    هر تنسور در دیکشنری خروجی، لیبل‌های یک تایم‌فریم برای کل بچ (batch) است.
    """
    # بازسازی ساختار داده: تبدیل لیست دیکشنری‌ها به دیکشنری لیست‌ها
    out = {tf: [lbl[tf] for lbl in labels_list] for tf in ["5m", "30m", "1h", "1d"]}
    # تبدیل لیست‌های داخلی به تنسور
    for tf, data in out.items():
        out[tf] = torch.tensor(data, dtype=torch.long).to(DEVICE)
    return out

EPOCHS = 8
best_val = 1e12
save_path = "best_minigtp_multihead.pt"

for epoch in range(1, EPOCHS+1):
    model.train()
    running_loss = 0.0
    nb = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch} train")
    for seq_batch, labels_batch in pbar:
        seq_batch = seq_batch.to(DEVICE)
        label_tensors = labels_to_tensors(labels_batch)
        outs = model(seq_batch)
        loss = 0.0
        # محاسبه لاس (Loss) برای تمام تایم‌فریم‌ها و تمام ویژگی‌ها
        for tf in ["5m","30m","1h","1d"]:
            for fi, feat in enumerate(CANDLE_FEATS):
                # گرفتن توکن‌های گلوبال از لیبل‌ها
                target = label_tensors[tf][:,fi] # (B,)
                # تبدیل توکن گلوبال به ایندکس محلی (از ۰ تا n_bins-1) برای هر head
                rng = TOKEN_MAP["tf"][tf][f"{tf}_{feat}"]
                local_target = target - rng[0]

                logits = outs[tf][feat] # (B, vocab_size_for_head)
                loss = loss + ce(logits, local_target)
        # به‌روزرسانی وزن‌ها
        optim.zero_grad()
        loss.backward()
        optim.step()
        running_loss += loss.item(); nb += 1
        pbar.set_postfix({"loss": running_loss/nb})
    # validation
    model.eval()
    vloss = 0.0; vcnt = 0
    with torch.no_grad():
        for seq_batch, labels_batch in val_loader:
            seq_batch = seq_batch.to(DEVICE)
            label_tensors = labels_to_tensors(labels_batch)
            outs = model(seq_batch)
            # محاسبه لاس اعتبارسنجی
            loss = 0.0
            for tf in ["5m","30m","1h","1d"]:
                for fi, feat in enumerate(CANDLE_FEATS):
                    target = label_tensors[tf][:,fi]
                    rng = TOKEN_MAP["tf"][tf][f"{tf}_{feat}"]
                    local_target = target - rng[0]

                    logits = outs[tf][feat]
                    loss = loss + ce(logits, local_target)
            vloss += loss.item()
            vcnt += 1
    avg_val = vloss / max(1,vcnt)
    print(f"Epoch {epoch} train_loss={running_loss/nb:.4f} val_loss={avg_val:.4f}")
    if avg_val < best_val:
        best_val = avg_val
        torch.save(model.state_dict(), save_path)
        print("Saved best model.")

# ---------- 12) Inference example (load best if available) ----------
if os.path.exists(save_path):
    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    print("Loaded best model:", save_path)

# take a sample from validation set
idx = val_idx[0]
seq_tokens, labels_true = dataset[idx]
seq_list = seq_tokens.tolist()
model.eval()
with torch.no_grad():
    out = model(seq_tokens.unsqueeze(0).to(DEVICE))
# pick argmax predictions
preds = {}
for tf in out.keys():
    preds[tf] = {}
    for feat in out[tf].keys():
        logits = out[tf][feat].cpu().numpy().squeeze()
        tok = int(np.argmax(logits))
        preds[tf][feat] = tok

# decode token -> approximate numeric using quantiles of training data
quantile_cache = {}
def token_to_value(tf, feat, tok):
    rng = TOKEN_MAP["tf"][tf][f"{tf}_{feat}"]
    bin_id = tok - rng[0]
    if tf not in quantile_cache:
        quantile_cache[tf] = {}
    if feat not in quantile_cache[tf]:
        arr = df_combined[f"{tf}_{feat}"].dropna().values
        # prepare quantiles (midpoint of each bin)
        n = discretizers[f"{tf}_{feat}"].n_bins
        qs = [min(0.999, max(0.0, (i+0.5)/n)) for i in range(n)]
        quantile_cache[tf][feat] = np.quantile(arr, qs)
    arrq = quantile_cache[tf][feat]
    bin_id = max(0, min(len(arrq)-1, bin_id))
    return float(arrq[bin_id])

decoded = {}
for tf in preds.keys():
    decoded[tf] = {feat: token_to_value(tf, feat, tok) for feat, tok in preds[tf].items()}

print("Decoded approximate predicted features for next candles (by timeframe):")
for tf, d in decoded.items():
    print(tf, d)

# convert predicted ret for 5m to price example
# پیدا کردن قیمت بسته شدن (close) آخرین کندل ۵ دقیقه‌ای در دنباله ورودی این نمونه
_, idxs, _ = samples[idx] # گرفتن ایندکس‌های مربوط به این نمونه
last_pos_5m = idxs['5m']
cur_close_5m = tf_dfs["5m"]["5m_close"].iloc[last_pos_5m]

pred_ret_5m = decoded["5m"]["ret"]
pred_price_5m = float(cur_close_5m * math.exp(pred_ret_5m))
print("Current close 5m:", cur_close_5m, "Predicted next close (approx):", pred_price_5m)

# ===============================
# End of notebook
# ===============================
