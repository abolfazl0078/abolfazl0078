# Multi-head Transformer pipeline (ready for Colab)
# - Inputs: eurusd_clean.csv (2015-2025), fred_fundamental_data_for_ai.csv (2000-2025)
# - Timeframe chosen: hourly
# - Outputs: tokenizer model, token_ids, dataset, model checkpoints

# ========== 0. نصب نیازمندی‌ها ==========
import os
try:
    import sentencepiece as spm
    import num2words
    import pandas as pd
    import torch
except Exception:
    os.system('pip install -q sentencepiece num2words pandas torch torchvision torchaudio')
    import sentencepiece as spm
    import num2words
    import pandas as pd
    import torch

# ========== 1. تنظیمات ==========
import os, math, re, json, time, numpy as np
from datetime import datetime, timedelta
from num2words import num2words

# Paths - adjust if needed
EURUSD_CSV = "eurusd_clean.csv"
FRED_CSV  = "fred_fundamental_data_for_ai.csv"

# outputs
SP_PREFIX = "eurusd_sp"
SP_VOCAB = 16000
TEXT_FILE_FOR_SP = "eurusd_for_sp.txt"
TOKEN_IDS_NPY = "eurusd_token_ids.npy"
SP_MODEL = f"{SP_PREFIX}.model"

# model / training params
MAX_SEQ_LEN = 256
BATCH_SIZE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 3
LEARNING_RATE = 5e-5
WARMUP_STEPS = 200
WEIGHTS = {"text": 0.1, "price": 0.7, "fred": 0.2}  # loss weights; tune as needed

MODEL_CONFIG = {
    "d_model": 512, "n_heads": 8, "n_layers": 6, "d_ff": 2048, "dropout": 0.1
}

print("Device:", DEVICE)

# ========== 2. خواندن و preproc قیمت‌ها (تبدیل به تایم‌فریم ساعتانه) ==========
def read_and_resample_eurusd(path, timeframe="H"):
    # expect timestamp column (try to detect common names)
    df = pd.read_csv(path)
    # find datetime column
    dt_col = None
    for c in ["datetime","time","Date","date","Timestamp","timestamp"]:
        if c in df.columns:
            dt_col = c; break
    # if no datetime, try to build from date+time or from first column
    if dt_col is None:
        # try first column if it looks like date or combined
        first = df.columns[0]
        df.rename(columns={first:"datetime"}, inplace=True)
        dt_col = "datetime"
    # coerce to datetime
    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    # normalize column names to lower
    cols = {c:c.lower() for c in df.columns}
    df.rename(columns=cols, inplace=True)
    # require open/high/low/close
    for c in ["open","high","low","close"]:
        if c not in df.columns:
            raise ValueError(f"Missing column {c} in eurusd csv")
    df = df.set_index(dt_col).sort_index()
    # resample to hourly OHLCV (if original is finer)
    ohlcv = df[["open","high","low","close"]].resample(timeframe).agg({
        "open":"first","high":"max","low":"min","close":"last"
    }).dropna()
    # you can aggregate volume if exists - optional
    if "volume" in df.columns:
        vol = df["volume"].resample(timeframe).sum().reindex(ohlcv.index)
        ohlcv["volume"] = vol.fillna(0)
    else:
        ohlcv["volume"] = 0
    ohlcv = ohlcv.reset_index().rename(columns={ohlcv.index.name:"datetime"})
    return ohlcv

print("Reading EURUSD...")
eur = read_and_resample_eurusd(EURUSD_CSV, timeframe="H")
print("EUR shape:", eur.shape)

# ========== 3. خواندن FRED و هم‌ترازسازی به ساعتانه ==========
def read_and_align_fred(path, target_index):
    # read FRED (assume a timestamp or date column + numeric series in other columns)
    fred = pd.read_csv(path)
    # try to detect date column
    dt_col = None
    for c in ["date","DATE","timestamp","datetime"]:
        if c in fred.columns:
            dt_col = c; break

    if dt_col is None:
        # If no date column, try to build from year/month
        if "year" in fred.columns and "month" in fred.columns:
            fred["datetime"] = pd.to_datetime(fred["year"].astype(str) + '-' + fred["month"].astype(str) + '-01', errors="coerce")
            dt_col = "datetime"
        else:
            raise ValueError("FRED file must contain a date column named date/DATE/timestamp/datetime, or 'year' and 'month' columns.")

    fred[dt_col] = pd.to_datetime(fred[dt_col], errors="coerce")
    # Drop rows with invalid dates (NaT) before further processing
    fred.dropna(subset=[dt_col], inplace=True)
    # Remove duplicates based on the new datetime column before setting the index
    fred.drop_duplicates(subset=[dt_col], keep='last', inplace=True)
    fred = fred.set_index(dt_col).sort_index()
    # forward-fill or interpolate to match hourly index
    # target_index is a DatetimeIndex for eur rows
    fred_reindexed = fred.reindex(target_index, method="ffill")  # forward fill monthly/quarterly to hourly
    fred_reindexed = fred_reindexed.fillna(method="ffill").fillna(0)
    # return as DataFrame aligned with target_index
    return fred_reindexed.reset_index(drop=True)

print("Reading FRED and aligning...")
fred_aligned = read_and_align_fred(FRED_CSV, eur.set_index("datetime").index)
print("FRED aligned shape:", fred_aligned.shape)

# ========== 4. تولید متن برای هر کندل (KEEP numeric targets separate) ==========
def price_to_words_short(p):
    # short english words for readability (but we'll keep numeric targets too)
    integer = int(math.floor(p))
    decimal = int(round((p - integer) * 100))
    if decimal == 0:
        return num2words(integer)
    return f"{num2words(integer)} point {num2words(decimal)}"

def candle_buckets_num(o,h,l,c):
    rng = h - l
    # use relative thresholds suitable for forex/gold? we keep simple here
    if rng < 0.0005:
        rng_s = "small"
    elif rng < 0.0015:
        rng_s = "medium"
    else:
        rng_s = "large"
    trend = "bullish" if c>o else "bearish" if c<o else "neutral"
    vol = "low" if rng_s=="small" else "medium" if rng_s=="medium" else "high"
    upper = h - max(o,c); lower = min(o,c)-l
    uw = "long" if upper > (rng*0.4) else "short"
    lw = "long" if lower > (rng*0.4) else "short"
    body_type = "small_body" if abs(c-o) < rng*0.3 else "large_body"
    return trend, rng_s, vol, uw, lw, body_type

def candle_to_text(row):
    o,h,l,c = row["open"], row["high"], row["low"], row["close"]
    trend, rng_s, vol, uw, lw, btype = candle_buckets_num(o,h,l,c)
    open_w = price_to_words_short(o)
    close_w = price_to_words_short(c)
    structured = f"trend:{trend} volatility:{vol} range:{rng_s} body:{btype} upper_wick:{uw} lower_wick:{lw}"
    desc = f"The pair opened at {open_w}, traded in a {rng_s} range with {vol} volatility, formed a {btype}, and closed at {close_w}."
    return structured + " " + desc

print("Generating textual descriptions...")
texts = [candle_to_text(r) for _, r in eur.iterrows()]

# ========== 5. Prepare targets (price & fred) ==========
# price_target: we can predict next-step close and log-return as regression targets
closes = eur["close"].values
# next close (shift -1)
next_close = np.concatenate([closes[1:], [closes[-1]]])
# log return
ret = np.log(next_close) - np.log(closes)
# volatility proxy: range / close
vol_proxy = (eur["high"].values - eur["low"].values) / eur["close"].values

price_targets = np.stack([next_close, ret, vol_proxy], axis=1)  # shape (N,3)
fred_targets = fred_aligned.values.astype(np.float32)  # shape (N, num_fred_features)

print("price_targets shape:", price_targets.shape, "fred_targets shape:", fred_targets.shape)

# ========== 6. Train SentencePiece on generated texts ==========
with open(TEXT_FILE_FOR_SP, "w", encoding="utf-8") as f:
    for t in texts:
        f.write(t.replace("\n"," ") + "\n")

vocab_size = SP_VOCAB
# robust trainer (lower vocab if sentencepiece complains)
while True:
    try:
        spm.SentencePieceTrainer.train(
            f"--input={TEXT_FILE_FOR_SP} --model_prefix={SP_PREFIX} --vocab_size={vocab_size} --model_type=unigram --character_coverage=1.0"
        )
        break
    except Exception as e:
        msg = str(e)
        m = re.search(r"vocab_size.*?(\d+)", msg)
        if m:
            vocab_size = max(1000, int(m.group(1)))
        else:
            # reduce by half and retry
            vocab_size = max(2000, vocab_size // 2)
        print("Reducing vocab to", vocab_size, "and retrying...")

sp = spm.SentencePieceProcessor()
sp.load(SP_MODEL)
print("SP vocab size:", sp.get_piece_size())

# ========== 7. Encode texts -> ids (pad to MAX_SEQ_LEN). Keep pad id = sp.pad_id() if available ==========
pad_id = 0
if hasattr(sp, "pad_id"):
    try:
        pad_id = sp.pad_id()
    except:
        pad_id = 0

def encode_and_pad(text):
    ids = sp.encode_as_ids(text)
    if len(ids) >= MAX_SEQ_LEN:
        return ids[:MAX_SEQ_LEN]
    else:
        return ids + [pad_id] * (MAX_SEQ_LEN - len(ids))

token_ids = np.array([encode_and_pad(t) for t in texts], dtype=np.int32)
np.save(TOKEN_IDS_NPY, token_ids)
print("token_ids shape:", token_ids.shape)

# ========== 8. PyTorch Dataset & DataLoader (returns input_ids, attn_mask, price_target, fred_target) ==========
import torch
from torch.utils.data import Dataset, DataLoader

class MultiTaskDataset(Dataset):
    def __init__(self, token_ids, price_targets, fred_targets):
        self.token_ids = token_ids
        self.price_targets = price_targets.astype(np.float32)
        self.fred_targets = fred_targets.astype(np.float32)
    def __len__(self):
        return len(self.token_ids)
    def __getitem__(self, idx):
        inp = self.token_ids[idx]
        mask = (inp != pad_id).astype(np.int64)
        return {
            "input_ids": torch.tensor(inp, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "price_target": torch.tensor(self.price_targets[idx], dtype=torch.float32),
            "fred_target": torch.tensor(self.fred_targets[idx], dtype=torch.float32)
        }

dataset = MultiTaskDataset(token_ids, price_targets, fred_targets)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# ========== 9. Model: shared GPT-like body + 3 heads ==========
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model*3)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2,0,3,1,4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # shapes (B, n_heads, T, head_dim)
        att = (q @ k.transpose(-2,-1)) * self.scale
        # causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v)
        y = y.transpose(1,2).contiguous().view(B, T, C)
        return self.dropout(self.out(y))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model), nn.Dropout(dropout))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class MultiHeadTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_seq_len, dropout, price_out_dim, fred_out_dim):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        # Heads
        self.head_text = nn.Linear(d_model, vocab_size, bias=False)  # LM head (per token)
        self.head_price = nn.Linear(d_model, price_out_dim)         # regression from last token
        self.head_fred  = nn.Linear(d_model, fred_out_dim)          # regression from last token
        # initialize
        nn.init.normal_(self.pos_emb, std=0.02)

    def forward(self, input_ids, attention_mask=None):
        x = self.tok_emb(input_ids) + self.pos_emb[:, :input_ids.size(1), :]
        x = self.drop(x)
        for b in self.blocks: x = b(x)
        x = self.ln_f(x)
        logits_text = self.head_text(x)            # (B, T, V)
        pooled = x[:, -1, :]                       # last token pooled representation (B, d_model)
        pred_price = self.head_price(pooled)       # (B, price_dim)
        pred_fred  = self.head_fred(pooled)        # (B, fred_dim)
        return logits_text, pred_price, pred_fred

price_dim = price_targets.shape[1]
fred_dim = fred_targets.shape[1]

model = MultiHeadTransformer(sp.get_piece_size(), MODEL_CONFIG["d_model"], MODEL_CONFIG["n_heads"],
                             MODEL_CONFIG["n_layers"], MODEL_CONFIG["d_ff"], MAX_SEQ_LEN,
                             MODEL_CONFIG["dropout"], price_dim, fred_dim).to(DEVICE)

print("Model params:", sum(p.numel() for p in model.parameters()))

# ========== 10. Losses, optimizer, scheduler ==========
import torch.optim as optim
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.startswith("cuda")))

TOTAL_STEPS = len(loader) * EPOCHS
def get_lr(step):
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step / max(1, WARMUP_STEPS))
    progress = (step - WARMUP_STEPS) / max(1, (TOTAL_STEPS - WARMUP_STEPS))
    return 0.5 * LEARNING_RATE * (1.0 + math.cos(math.pi * progress))

# loss functions
ce_loss = nn.CrossEntropyLoss(ignore_index=pad_id)  # text LM loss (ignore pad)
mse_loss = nn.MSELoss()

# ========== 11. Training loop ==========
step = 0
model.train()
for epoch in range(EPOCHS):
    t0 = time.time()
    for batch in loader:
        lr = get_lr(step)
        optimizer.param_groups[0]["lr"] = lr

        input_ids = batch["input_ids"].to(DEVICE)  # (B, T)
        price_t = batch["price_target"].to(DEVICE) # (B, price_dim)
        fred_t  = batch["fred_target"].to(DEVICE)  # (B, fred_dim)

        with torch.cuda.amp.autocast(enabled=(DEVICE.startswith("cuda"))):
            logits_text, pred_price, pred_fred = model(input_ids)
            # Text LM loss: predict next token
            logits_shift = logits_text[:, :-1, :].contiguous()
            target_shift = input_ids[:, 1:].contiguous()
            loss_text = ce_loss(logits_shift.view(-1, logits_shift.size(-1)), target_shift.view(-1))
            # Price loss (regression)
            loss_price = mse_loss(pred_price, price_t)
            # FRED loss
            loss_fred = mse_loss(pred_fred, fred_t)
            # total weighted loss
            loss = WEIGHTS["text"] * loss_text + WEIGHTS["price"] * loss_price + WEIGHTS["fred"] * loss_fred

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if step % 200 == 0:
            print(f"Epoch {epoch} step {step}/{TOTAL_STEPS} lr {lr:.2e} loss_total {loss.item():.4f} (text {loss_text.item():.4f} price {loss_price.item():.6f} fred {loss_fred.item():.6f})")
        step += 1

    # end epoch checkpoint
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step
    }, f"multihead_checkpoint_epoch{epoch}.pt")
    print("Saved checkpoint epoch", epoch, "time:", time.time()-t0)

# ========== 12. Evaluation / generation example ==========
model.eval()
def generate_text_and_price(prompt_text, max_new_tokens=80, temperature=1.0, top_p=0.9):
    ids = sp.encode_as_ids(prompt_text)
    input_ids = torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)
    # pad if needed to MAX_SEQ_LEN
    if input_ids.size(1) < MAX_SEQ_LEN:
        padding = torch.full((1, MAX_SEQ_LEN - input_ids.size(1)), pad_id, dtype=torch.long, device=DEVICE)
        input_ids = torch.cat([input_ids, padding], dim=1)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits_text, pred_price, pred_fred = model(input_ids)
            logits = logits_text[:, input_ids.size(1)-1, :] / max(1e-9, temperature)
            probs = F.softmax(logits, dim=-1)
            # nucleus sampling
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumulative = torch.cumsum(sorted_probs, dim=-1)
            cutoff = cumulative > top_p
            if cutoff[0,0]:
                cutoff[0,0] = False
            sorted_probs[cutoff] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            next_id = torch.multinomial(sorted_probs, num_samples=1)
            next_token = sorted_idx.gather(-1, next_id)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if input_ids.size(1) > MAX_SEQ_LEN:
                input_ids = input_ids[:, -MAX_SEQ_LEN:]
        # final preds
        logits_text, pred_price, pred_fred = model(input_ids)
        final_price = pred_price.detach().cpu().numpy()
        final_fred  = pred_fred.detach().cpu().numpy()
        # decode text from last MAX_SEQ_LEN tokens
        out_ids = input_ids[0].detach().cpu().numpy().tolist()
        decoded = sp.decode(out_ids)
        return decoded, final_price, final_fred

# quick test:
sample_prompt = texts[-5]  # last few
decoded, price_pred, fred_pred = generate_text_and_price(sample_prompt[:200])
print("Prompt:", sample_prompt[:200])
print("Generated text:", decoded[:400])
print("Price pred:", price_pred)
print("Fred pred shape:", fred_pred.shape)