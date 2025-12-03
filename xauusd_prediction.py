# ============== 0. نصب نیازمندی‌ها ============
# این سلول را یک بار در ابتدای اجرای نوتبوک در کولب اجرا کنید.
try:
    import sentencepiece
except ImportError:
    import os
    print("Installing required libraries...")
    os.system('pip install -q sentencepiece num2words pandas torch torchvision torchaudio')
    print("Libraries installed. Please restart the runtime if necessary.")


# ============== 1. تنظیمات اولیه ============
import os, math, json, random, time, re
from datetime import datetime
import numpy as np
import pandas as pd
from num2words import num2words
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# مسیر فایل دیتا
# توجه: فایل DAT_ASCII_XAUUSD_M1_2024.csv باید در کنار همین نوتبوک آپلود شود.
INPUT_CSV = "DAT_ASCII_XAUUSD_M1_2024.csv"
OUTPUT_TEXT_CSV = "XAUUSD_2024_transformer_text.csv"
SP_MODEL_PREFIX = "xauusd_sp"
SP_VOCAB_SIZE = 32000  # مقدار اولیه بالا؛ کد به صورت خودکار آن را تنظیم خواهد کرد
MAX_SEQ_LEN = 256
BATCH_SIZE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Hyperparams مدل
MODEL_CONFIG = {
    "d_model": 768, "n_heads": 12, "n_layers": 8, "d_ff": 3072,
    "dropout": 0.1, "max_seq_len": MAX_SEQ_LEN
}
print(f"Using device: {DEVICE}")

# ============== 2. خواندن و پاک‌سازی دیتا =============
pattern = re.compile(r"^(\d{8}\s+\d{6});([\d\.]+);([\d\.]+);([\d\.]+);([\d\.]+);(\d+)")
rows = []
if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"فایل ورودی در مسیر '{INPUT_CSV}' یافت نشد. لطفاً فایل را آپلود کنید.")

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

df = pd.DataFrame(rows)
print(f"تعداد {len(df)} سطر خوانده شد.")
if df.empty:
    raise ValueError("دیتافریم خالی است. فرمت فایل را بررسی کنید.")

# ============== 3. تبدیل قیمت‌ها به متن توصیفی ============
def price_to_words(price):
    price = float(price)
    integer = int(math.floor(price))
    decimal = round((price - integer) * 100)
    return f"{num2words(integer)} point {num2words(decimal)}" if decimal != 0 else num2words(integer)

def candle_buckets(o, h, l, c):
    trend = "bullish" if c > o else "bearish" if c < o else "neutral"
    range_size = h - l
    rng = "small" if range_size < 0.5 else "medium" if range_size < 1.5 else "large"
    volatility = "low" if rng == "small" else "medium" if rng == "medium" else "high"
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    uw = "long" if upper_wick > (range_size * 0.4) else "short"
    lw = "long" if lower_wick > (range_size * 0.4) else "short"
    body_type = "small_body" if abs(c - o) < (range_size * 0.3) else "large_body"
    return trend, volatility, rng, uw, lw, body_type

def candle_to_sentence(row):
    trend, vol, rng, uw, lw, btype = candle_buckets(row["open"], row["high"], row["low"], row["close"])
    open_w, close_w = price_to_words(row["open"]), price_to_words(row["close"])
    structured = f"trend:{trend} volatility:{vol} range:{rng} body:{btype} upper_wick:{uw} lower_wick:{lw}"
    desc = f"Gold opened around {open_w}, showed {vol} volatility in a {rng} range, formed a {btype} with {uw} upper and {lw} lower wicks, and closed at {close_w}."
    return f"{structured} {desc}"

df["text"] = df.apply(candle_to_sentence, axis=1)
df.to_csv(OUTPUT_TEXT_CSV, index=False)
print(f"دیتا به صورت متنی در فایل '{OUTPUT_TEXT_CSV}' ذخیره شد.")

# ============== 4. آموزش Tokenizer هوشمند ============
TXT_FOR_SP = "xauusd_for_sp.txt"
with open(TXT_FOR_SP, "w", encoding="utf-8") as f:
    for t in df["text"].astype(str):
        f.write(t.replace("\n", " ") + "\n")

def train_sp_model_robustly(input_file, model_prefix, initial_vocab_size):
    vocab_size = initial_vocab_size
    while True:
        try:
            spm.SentencePieceTrainer.train(
                f'--input={input_file} --model_prefix={model_prefix} --vocab_size={vocab_size} '
                '--character_coverage=1.0 --model_type=unigram'
            )
            print(f"Tokenizer با موفقیت و با اندازه واژگان {vocab_size} ساخته شد.")
            return vocab_size
        except RuntimeError as e:
            match = re.search(r"vocabulary size is too high\. Please set it to a value <= (\d+)", str(e))
            if match:
                new_size = int(match.group(1))
                print(f"اندازه واژگان زیاد است. کاهش از {vocab_size} به {new_size}.")
                vocab_size = new_size
            else:
                raise e

final_vocab_size = train_sp_model_robustly(TXT_FOR_SP, SP_MODEL_PREFIX, SP_VOCAB_SIZE)
sp = spm.SentencePieceProcessor()
sp.load(f"{SP_MODEL_PREFIX}.model")
print(f"اندازه نهایی واژگان: {sp.get_piece_size()}")

# ============== 5. آماده‌سازی دیتاست ============
def encode_text_to_ids(text, sp, max_len):
    ids = sp.encode_as_ids(text)
    return ids[:max_len] + [0] * (max_len - len(ids))

token_ids = np.array([encode_text_to_ids(t, sp, MAX_SEQ_LEN) for t in df["text"].astype(str)], dtype=np.int32)
np.save("XAUUSD_token_ids.npy", token_ids)
print(f"توکن‌ها در آرایه با ابعاد {token_ids.shape} ذخیره شدند.")

# ============== 6. لودر دیتا PyTorch ============
class SeqDataset(Dataset):
    def __init__(self, arr): self.arr = arr
    def __len__(self): return len(self.arr)
    def __getitem__(self, idx): return torch.tensor(self.arr[idx], dtype=torch.long)

loader = DataLoader(SeqDataset(token_ids), batch_size=BATCH_SIZE, shuffle=True)

# ============== 7. مدل GPT-like ============
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) * self.scale
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(causal_mask, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.proj(y))

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model), nn.Dropout(dropout))
    def forward(self, x): return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))

class GPTLikeModel(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, max_seq_len, dropout):
        super().__init__()
        self.tok_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
    def forward(self, input_ids):
        tok_emb = self.tok_embedding(input_ids)
        pos_emb = self.pos_embedding[:, :input_ids.size(1), :]
        x = self.drop(tok_emb + pos_emb)
        for block in self.blocks: x = block(x)
        return self.head(self.ln_f(x))

model = GPTLikeModel(vocab_size=sp.get_piece_size(), **MODEL_CONFIG).to(DEVICE)
print(f"تعداد پارامترهای مدل: {sum(p.numel() for p in model.parameters()):,}")

# ============== 8. حلقه آموزش ============
import torch.optim as optim
EPOCHS, LEARNING_RATE, WARMUP_STEPS = 3, 5e-5, 200
TOTAL_STEPS = len(loader) * EPOCHS
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.startswith("cuda"))

def get_lr(step):
    if step < WARMUP_STEPS: return LEARNING_RATE * (step / WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / (TOTAL_STEPS - WARMUP_STEPS)
    return 0.5 * LEARNING_RATE * (1.0 + math.cos(math.pi * progress))

step = 0
model.train()
for epoch in range(EPOCHS):
    for batch in loader:
        optimizer.param_groups[0]["lr"] = get_lr(step)
        input_ids = batch.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=DEVICE.startswith("cuda")):
            logits = model(input_ids)
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), input_ids[:, 1:].reshape(-1), ignore_index=0)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if step % 200 == 0:
            print(f"Epoch {epoch}, گام {step}/{TOTAL_STEPS}, Loss: {loss.item():.4f}, LR: {optimizer.param_groups[0]['lr']:.6e}")
        step += 1

    torch.save(model.state_dict(), f"gpt_like_checkpoint_epoch{epoch}.pth")
    print(f"چک‌پوینت پایان Epoch {epoch} ذخیره شد.")

# ============== 9. نمونه‌سازی (Generation) ============
def generate(model, sp, prompt_text, max_new_tokens=100, temperature=1.0, top_p=0.9):
    model.eval()
    ids = sp.encode_as_ids(prompt_text)
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(input_ids)[:, -1, :] / temperature
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
            sorted_indices_to_remove[0] = 0

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            logits[:, indices_to_remove] = -float('Inf')

            next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            input_ids = torch.cat((input_ids, next_id), dim=1)
            if input_ids.size(1) >= MAX_SEQ_LEN: break

    return sp.decode(input_ids[0].tolist())

prompt = df["text"].iloc[-1][:200]
print("\n--- نمونه‌سازی ---")
print(f"Prompt: {prompt}")
print(f"Generated: {generate(model, sp, prompt)}")
