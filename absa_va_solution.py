#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ABSA + Valence-Arousal Triplet Extraction
Complete solution for Google Colab
Upload laptop_train.jsonl and test_data.jsonl to Colab before running.
"""

# ============================================================
# CELL 1: Install dependencies
# ============================================================
# !pip install transformers datasets accelerate -q

import json, os, re, random, warnings, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from collections import defaultdict
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# ============================================================
# CELL 2: Load & preprocess data
# ============================================================
def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

# Update paths for Colab (upload files first)
TRAIN_PATH = "laptop_train.jsonl"
TEST_PATH = "test_data.jsonl"

train_raw = load_jsonl(TRAIN_PATH)
test_raw = load_jsonl(TEST_PATH)

print(f"Train samples: {len(train_raw)}, Test samples: {len(test_raw)}")
print(f"Sample train: {json.dumps(train_raw[0], indent=2)[:300]}")

# ============================================================
# CELL 3: Parse VA scores and build training examples
# ============================================================
def parse_va(va_str):
    """Parse 'V#A' string to (valence, arousal) floats."""
    parts = va_str.split("#")
    return float(parts[0]), float(parts[1])

def clean_text(text):
    """Remove backtick markers and normalize spaces."""
    text = text.replace("` `", "").replace("`", "")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

training_examples = []
for item in train_raw:
    text = clean_text(item["Text"])
    for quad in item.get("Quadruplet", []):
        aspect = quad["Aspect"]
        opinion = quad["Opinion"]
        va_str = quad["VA"]
        valence, arousal = parse_va(va_str)
        training_examples.append({
            "text": text,
            "aspect": aspect if aspect != "NULL" else "",
            "opinion": opinion if opinion != "NULL" else "",
            "valence": valence,
            "arousal": arousal,
        })

print(f"Total training triplets: {len(training_examples)}")
print(f"Example: {training_examples[0]}")

# Valence/Arousal statistics
vals = [e["valence"] for e in training_examples]
aros = [e["arousal"] for e in training_examples]
print(f"Valence range: [{min(vals):.2f}, {max(vals):.2f}], mean: {np.mean(vals):.2f}")
print(f"Arousal range: [{min(aros):.2f}, {max(aros):.2f}], mean: {np.mean(aros):.2f}")

# ============================================================
# CELL 4: Dataset class
# ============================================================
MODEL_NAME = "microsoft/deberta-v3-small"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
MAX_LEN = 256

class ABSAVADataset(Dataset):
    """
    Each sample: text + aspect + opinion -> valence, arousal
    We encode: [CLS] text [SEP] aspect [SEP] opinion [SEP]
    """
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        text = ex["text"]
        aspect = ex["aspect"] if ex["aspect"] else "none"
        opinion = ex["opinion"] if ex["opinion"] else "none"

        # Encode with aspect and opinion as second segment
        combined = f"Aspect: {aspect} | Opinion: {opinion}"
        encoding = tokenizer(
            text, combined,
            max_length=MAX_LEN, padding="max_length",
            truncation=True, return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "valence": torch.tensor(ex["valence"], dtype=torch.float),
            "arousal": torch.tensor(ex["arousal"], dtype=torch.float),
        }

# Split train/val
train_ex, val_ex = train_test_split(training_examples, test_size=0.1, random_state=SEED)
train_dataset = ABSAVADataset(train_ex)
val_dataset = ABSAVADataset(val_ex)
print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

# ============================================================
# CELL 5: Model definition
# ============================================================
class ABSAVAModel(nn.Module):
    """
    Multi-task model:
    - Shared DeBERTa encoder
    - VA regression head (predicts valence & arousal)
    - Span detection head (BIO tags for aspect/opinion extraction)
    """
    def __init__(self, model_name, num_bio_tags=5):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size

        # VA Regression head
        self.va_head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 2)  # valence, arousal
        )

        # Span detection head (BIO: O, B-ASP, I-ASP, B-OPN, I-OPN)
        self.span_head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_bio_tags)
        )

    def forward(self, input_ids, attention_mask, task="va"):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        if task == "va":
            cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS]
            va_pred = self.va_head(cls_output)  # (batch, 2)
            return va_pred
        elif task == "span":
            seq_output = outputs.last_hidden_state
            span_logits = self.span_head(seq_output)  # (batch, seq_len, 5)
            return span_logits
        else:
            cls_output = outputs.last_hidden_state[:, 0, :]
            va_pred = self.va_head(cls_output)
            span_logits = self.span_head(outputs.last_hidden_state)
            return va_pred, span_logits

model = ABSAVAModel(MODEL_NAME).to(DEVICE)
total_params = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total params: {total_params:,}, Trainable: {trainable:,}")

# ============================================================
# CELL 6: Training
# ============================================================
BATCH_SIZE = 16
EPOCHS = 5
LR = 2e-5

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1*total_steps), num_training_steps=total_steps)
mse_loss_fn = nn.MSELoss()

def train_epoch(model, loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        targets = torch.stack([batch["valence"], batch["arousal"]], dim=1).to(DEVICE)

        va_pred = model(input_ids, attention_mask, task="va")
        loss = mse_loss_fn(va_pred, targets)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def eval_epoch(model, loader):
    model.eval()
    total_loss = 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            targets = torch.stack([batch["valence"], batch["arousal"]], dim=1).to(DEVICE)

            va_pred = model(input_ids, attention_mask, task="va")
            loss = mse_loss_fn(va_pred, targets)
            total_loss += loss.item()
            all_preds.append(va_pred.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    mae_v = np.mean(np.abs(all_preds[:, 0] - all_targets[:, 0]))
    mae_a = np.mean(np.abs(all_preds[:, 1] - all_targets[:, 1]))
    return total_loss / len(loader), mae_v, mae_a, all_preds, all_targets

print("=" * 60)
print("Starting Training...")
print("=" * 60)
best_val_loss = float("inf")
for epoch in range(EPOCHS):
    train_loss = train_epoch(model, train_loader, optimizer, scheduler)
    val_loss, mae_v, mae_a, _, _ = eval_epoch(model, val_loader)
    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | MAE_V: {mae_v:.4f} | MAE_A: {mae_a:.4f}")
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pt")
        print(f"  -> Saved best model (val_loss={val_loss:.4f})")

# ============================================================
# CELL 7: Evaluation on validation set
# ============================================================
print("\n" + "=" * 60)
print("Final Evaluation on Validation Set")
print("=" * 60)
model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
val_loss, mae_v, mae_a, val_preds, val_targets = eval_epoch(model, val_loader)

# Detailed metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

rmse_v = np.sqrt(mean_squared_error(val_targets[:, 0], val_preds[:, 0]))
rmse_a = np.sqrt(mean_squared_error(val_targets[:, 1], val_preds[:, 1]))
r2_v = r2_score(val_targets[:, 0], val_preds[:, 0])
r2_a = r2_score(val_targets[:, 1], val_preds[:, 1])
pearson_v = np.corrcoef(val_targets[:, 0], val_preds[:, 0])[0, 1]
pearson_a = np.corrcoef(val_targets[:, 1], val_preds[:, 1])[0, 1]

print(f"\n{'Metric':<25} {'Valence':>10} {'Arousal':>10}")
print("-" * 47)
print(f"{'MSE Loss':<25} {mean_squared_error(val_targets[:,0], val_preds[:,0]):>10.4f} {mean_squared_error(val_targets[:,1], val_preds[:,1]):>10.4f}")
print(f"{'RMSE':<25} {rmse_v:>10.4f} {rmse_a:>10.4f}")
print(f"{'MAE':<25} {mae_v:>10.4f} {mae_a:>10.4f}")
print(f"{'R² Score':<25} {r2_v:>10.4f} {r2_a:>10.4f}")
print(f"{'Pearson Correlation':<25} {pearson_v:>10.4f} {pearson_a:>10.4f}")

# ============================================================
# CELL 8: Inference on test data - Aspect/Opinion extraction + VA prediction
# ============================================================
print("\n" + "=" * 60)
print("Inference on Test Data")
print("=" * 60)

# Simple keyword-based aspect/opinion extraction for test data
ASPECT_KEYWORDS = {
    "laptop": ["laptop", "computer", "notebook", "chromebook", "netbook", "pc", "machine", "device", "unit", "system"],
    "screen": ["screen", "display", "monitor", "resolution"],
    "keyboard": ["keyboard", "keys", "keypad", "touchpad", "trackpad"],
    "battery": ["battery", "battery life", "charging"],
    "performance": ["speed", "performance", "processor", "cpu", "fast", "slow"],
    "speaker": ["speaker", "speakers", "sound", "audio", "volume"],
    "design": ["design", "build", "weight", "size", "lightweight", "heavy", "thin", "sleek"],
    "price": ["price", "cost", "value", "money", "expensive", "cheap", "affordable"],
    "service": ["service", "staff", "waiter", "waitress", "server", "bartender"],
    "food": ["food", "meal", "dish", "menu", "pizza", "burger", "sushi", "chicken", "salad", "steak",
             "pasta", "soup", "sandwich", "fries", "rice", "sauce", "bread", "crust", "pork", "beef",
             "seafood", "shrimp", "oyster", "crab", "fish", "wing", "taco"],
    "atmosphere": ["atmosphere", "ambiance", "decor", "interior", "place", "restaurant", "cafe"],
    "drink": ["drink", "coffee", "beer", "cocktail", "tea", "wine", "margarita", "latte"],
}

OPINION_POSITIVE = ["great", "good", "excellent", "amazing", "wonderful", "fantastic", "awesome", "perfect",
                    "delicious", "fresh", "nice", "best", "love", "beautiful", "incredible", "outstanding",
                    "impressive", "superb", "tasty", "friendly", "fast", "quick", "crisp", "bright",
                    "comfortable", "smooth", "tender", "fabulous", "phenomenal", "exceptional"]
OPINION_NEGATIVE = ["bad", "terrible", "horrible", "awful", "worst", "poor", "slow", "disappointing",
                    "bland", "cold", "rude", "overpriced", "mediocre", "small", "weak", "broken",
                    "overcooked", "greasy", "boring", "floppy", "lackluster", "dismal"]

def extract_aspects_opinions(text):
    """Extract aspect-opinion pairs from text using keyword matching."""
    text_lower = text.lower()
    words = text_lower.split()

    found_aspects = []
    for category, keywords in ASPECT_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                # Find the actual word in text
                for i, w in enumerate(words):
                    if kw in w.strip(",.!?;:"):
                        found_aspects.append((kw, category, i))
                        break

    found_opinions = []
    for w_idx, w in enumerate(words):
        w_clean = w.strip(",.!?;:'\"")
        if w_clean in OPINION_POSITIVE:
            found_opinions.append((w_clean, "positive", w_idx))
        elif w_clean in OPINION_NEGATIVE:
            found_opinions.append((w_clean, "negative", w_idx))

    # Pair aspects with nearest opinions
    pairs = []
    if found_aspects and found_opinions:
        for asp, cat, a_idx in found_aspects:
            nearest_op = min(found_opinions, key=lambda x: abs(x[2] - a_idx))
            pairs.append((asp, nearest_op[0]))
    elif found_aspects:
        for asp, cat, a_idx in found_aspects:
            pairs.append((asp, ""))
    elif found_opinions:
        for op, sent, o_idx in found_opinions:
            pairs.append(("", op))
    else:
        pairs.append(("", ""))

    # Deduplicate
    seen = set()
    unique_pairs = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            unique_pairs.append(p)
    return unique_pairs

def predict_va(model, text, aspect, opinion):
    """Predict VA for a given text + aspect + opinion."""
    model.eval()
    asp_str = aspect if aspect else "none"
    opn_str = opinion if opinion else "none"
    combined = f"Aspect: {asp_str} | Opinion: {opn_str}"
    encoding = tokenizer(text, combined, max_length=MAX_LEN, padding="max_length",
                         truncation=True, return_tensors="pt")
    with torch.no_grad():
        input_ids = encoding["input_ids"].to(DEVICE)
        attention_mask = encoding["attention_mask"].to(DEVICE)
        va_pred = model(input_ids, attention_mask, task="va")
    v, a = va_pred[0].cpu().numpy()
    v = np.clip(v, 1.0, 9.0)
    a = np.clip(a, 1.0, 9.0)
    return round(float(v), 2), round(float(a), 2)

# Run inference
model.load_state_dict(torch.load("best_model.pt", map_location=DEVICE))
results = []
for item in test_raw:
    text = clean_text(item["Text"])
    text_id = item["ID"]
    pairs = extract_aspects_opinions(text)

    triplets = []
    for aspect, opinion in pairs:
        v, a = predict_va(model, text, aspect, opinion)
        triplets.append({
            "Aspect": aspect if aspect else "NULL",
            "Opinion": opinion if opinion else "NULL",
            "VA": f"{v:.2f}#{a:.2f}"
        })

    results.append({
        "ID": text_id,
        "Text": item["Text"],
        "Triplets": triplets
    })

# Save results
with open("predictions.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

# Print sample predictions
print("\n--- Sample Predictions ---")
for r in results[:10]:
    print(f"\nID: {r['ID']}")
    print(f"Text: {r['Text'][:100]}...")
    for t in r["Triplets"]:
        print(f"  -> Aspect: {t['Aspect']:<20} Opinion: {t['Opinion']:<15} VA: {t['VA']}")

# ============================================================
# CELL 9: Comprehensive Evaluation Summary
# ============================================================
print("\n" + "=" * 60)
print("COMPREHENSIVE EVALUATION SUMMARY")
print("=" * 60)

# VA prediction quality on validation
print(f"\n1. VA REGRESSION (Validation Set, n={len(val_targets)})")
print(f"   {'Metric':<25} {'Valence':>10} {'Arousal':>10}")
print(f"   {'-'*45}")
print(f"   {'RMSE':<25} {rmse_v:>10.4f} {rmse_a:>10.4f}")
print(f"   {'MAE':<25} {mae_v:>10.4f} {mae_a:>10.4f}")
print(f"   {'R²':<25} {r2_v:>10.4f} {r2_a:>10.4f}")
print(f"   {'Pearson r':<25} {pearson_v:>10.4f} {pearson_a:>10.4f}")

# Distribution of predictions
print(f"\n2. PREDICTION DISTRIBUTION (Test Set)")
test_vas = [(t["VA"].split("#")) for r in results for t in r["Triplets"]]
test_v = [float(x[0]) for x in test_vas]
test_a = [float(x[1]) for x in test_vas]
print(f"   Total triplets predicted: {len(test_vas)}")
print(f"   Valence: mean={np.mean(test_v):.2f}, std={np.std(test_v):.2f}, range=[{min(test_v):.2f}, {max(test_v):.2f}]")
print(f"   Arousal: mean={np.mean(test_a):.2f}, std={np.std(test_a):.2f}, range=[{min(test_a):.2f}, {max(test_a):.2f}]")

# Aspect/Opinion extraction stats
asp_found = sum(1 for r in results for t in r["Triplets"] if t["Aspect"] != "NULL")
opn_found = sum(1 for r in results for t in r["Triplets"] if t["Opinion"] != "NULL")
total_trip = sum(len(r["Triplets"]) for r in results)
print(f"\n3. SPAN EXTRACTION (Test Set)")
print(f"   Triplets with aspect: {asp_found}/{total_trip} ({100*asp_found/total_trip:.1f}%)")
print(f"   Triplets with opinion: {opn_found}/{total_trip} ({100*opn_found/total_trip:.1f}%)")
print(f"   Avg triplets per sentence: {total_trip/len(results):.2f}")

# Error analysis on val set
print(f"\n4. ERROR ANALYSIS (Validation Set)")
errors_v = np.abs(val_preds[:, 0] - val_targets[:, 0])
errors_a = np.abs(val_preds[:, 1] - val_targets[:, 1])
for threshold in [0.5, 1.0, 1.5, 2.0]:
    pct_v = 100 * np.mean(errors_v <= threshold)
    pct_a = 100 * np.mean(errors_a <= threshold)
    print(f"   Within ±{threshold}: Valence={pct_v:.1f}%, Arousal={pct_a:.1f}%")

print("\n" + "=" * 60)
print("Pipeline complete! Results saved to predictions.json")
print("=" * 60)
