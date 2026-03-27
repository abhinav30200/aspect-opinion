# %% [markdown]
# # ABSA + Valence-Arousal Triplet Extraction
# ## Multi-Task Transformer (DeBERTa-v3)
# 
# **Task:** Extract (Aspect, Opinion, Valence-Arousal) triplets from text.
# 
# **Architecture:**
# - Shared DeBERTa encoder
# - Span detection head (BIO tagging) — learns aspects & opinions from training data
# - VA regression head — predicts Valence & Arousal
# 
# **Pipeline:** Train on `laptop_train.jsonl` → Predict on `test_data.jsonl`

# %%
!pip install transformers datasets accelerate -q

# %%
import json, os, re, random, warnings, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from collections import Counter
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {DEVICE}')

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# %%
def load_jsonl(path):
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

train_raw = load_jsonl('laptop_train.jsonl')
test_raw  = load_jsonl('test_data.jsonl')
print(f'Training samples: {len(train_raw)}')
print(f'Test samples:     {len(test_raw)}')

# %% [markdown]
# ## 2. Preprocessing & BIO Tag Generation
# Generate BIO tags from training data to teach the model where aspects and opinions are.

# %%
MODEL_NAME = 'microsoft/deberta-v3-small'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
MAX_LEN = 256

# BIO tag mapping: O=0, B-ASP=1, I-ASP=2, B-OPN=3, I-OPN=4
BIO_LABELS = {'O': 0, 'B-ASP': 1, 'I-ASP': 2, 'B-OPN': 3, 'I-OPN': 4}
NUM_BIO = len(BIO_LABELS)

def clean_text(text):
    text = text.replace('` `', '').replace('`', '')
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def parse_va(va_str):
    parts = va_str.split('#')
    return float(parts[0]), float(parts[1])

def find_span_in_tokens(tokens, span_text, tokenizer):
    """Find start/end token indices for a span text in the tokenized sequence."""
    if not span_text or span_text == 'NULL':
        return []
    span_ids = tokenizer.encode(span_text, add_special_tokens=False)
    if not span_ids:
        return []
    # Sliding window to find the span
    for i in range(len(tokens) - len(span_ids) + 1):
        if tokens[i:i+len(span_ids)] == span_ids:
            return list(range(i, i + len(span_ids)))
    # Fallback: try partial match (first token)
    for i in range(len(tokens)):
        if tokens[i] == span_ids[0]:
            end = min(i + len(span_ids), len(tokens))
            return list(range(i, end))
    return []

def create_bio_tags(text, quadruplets, tokenizer, max_len):
    """Create BIO tags aligned with tokenized text."""
    encoding = tokenizer(text, max_length=max_len, padding='max_length',
                        truncation=True, return_tensors='pt')
    input_ids = encoding['input_ids'].squeeze(0).tolist()
    bio_tags = [0] * max_len  # all O initially

    for quad in quadruplets:
        # Find aspect span
        if quad['Aspect'] != 'NULL':
            asp_indices = find_span_in_tokens(input_ids, quad['Aspect'], tokenizer)
            if asp_indices:
                bio_tags[asp_indices[0]] = 1  # B-ASP
                for idx in asp_indices[1:]:
                    bio_tags[idx] = 2  # I-ASP

        # Find opinion span
        if quad['Opinion'] != 'NULL':
            opn_indices = find_span_in_tokens(input_ids, quad['Opinion'], tokenizer)
            if opn_indices:
                bio_tags[opn_indices[0]] = 3  # B-OPN
                for idx in opn_indices[1:]:
                    bio_tags[idx] = 4  # I-OPN

    return bio_tags

print('Preprocessing functions ready.')
print(f'BIO labels: {BIO_LABELS}')

# %% [markdown]
# ## 3. Build Training Dataset

# %%
# Build sentence-level dataset for span detection
# Build triplet-level dataset for VA regression

span_data = []   # sentence-level: text + BIO tags
va_data = []     # triplet-level: text + aspect + opinion + VA

for item in train_raw:
    text = clean_text(item['Text'])
    quads = item.get('Quadruplet', [])

    # Span detection data (one per sentence)
    bio_tags = create_bio_tags(text, quads, tokenizer, MAX_LEN)
    span_data.append({'text': text, 'bio_tags': bio_tags})

    # VA regression data (one per triplet)
    for quad in quads:
        v, a = parse_va(quad['VA'])
        va_data.append({
            'text': text,
            'aspect': quad['Aspect'] if quad['Aspect'] != 'NULL' else '',
            'opinion': quad['Opinion'] if quad['Opinion'] != 'NULL' else '',
            'valence': v,
            'arousal': a
        })

print(f'Span detection samples (sentences): {len(span_data)}')
print(f'VA regression samples (triplets):   {len(va_data)}')

# Check BIO tag distribution
all_tags = [t for s in span_data for t in s['bio_tags']]
tag_counts = Counter(all_tags)
inv_labels = {v: k for k, v in BIO_LABELS.items()}
print(f'\nBIO tag distribution:')
for tag_id, count in sorted(tag_counts.items()):
    print(f'  {inv_labels[tag_id]}: {count}')

# %%
# Dataset classes

class SpanDataset(Dataset):
    """For training span detection (BIO tagging)."""
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        enc = tokenizer(item['text'], max_length=MAX_LEN, padding='max_length',
                       truncation=True, return_tensors='pt')
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'bio_tags': torch.tensor(item['bio_tags'], dtype=torch.long)
        }

class VADataset(Dataset):
    """For training VA regression."""
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        aspect = item['aspect'] if item['aspect'] else 'none'
        opinion = item['opinion'] if item['opinion'] else 'none'
        combined = f'Aspect: {aspect} | Opinion: {opinion}'
        enc = tokenizer(item['text'], combined, max_length=MAX_LEN,
                       padding='max_length', truncation=True, return_tensors='pt')
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'valence': torch.tensor(item['valence'], dtype=torch.float),
            'arousal': torch.tensor(item['arousal'], dtype=torch.float)
        }

# Train/Val split
span_train, span_val = train_test_split(span_data, test_size=0.1, random_state=SEED)
va_train, va_val = train_test_split(va_data, test_size=0.1, random_state=SEED)

span_train_ds = SpanDataset(span_train)
span_val_ds   = SpanDataset(span_val)
va_train_ds   = VADataset(va_train)
va_val_ds     = VADataset(va_val)

print(f'Span — Train: {len(span_train_ds)}, Val: {len(span_val_ds)}')
print(f'VA   — Train: {len(va_train_ds)},  Val: {len(va_val_ds)}')

# %% [markdown]
# ## 4. Model Architecture

# %%
class ABSAVAModel(nn.Module):
    def __init__(self, model_name, num_bio_tags=5):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        # VA Regression Head: [CLS] -> valence, arousal
        self.va_head = nn.Sequential(
            nn.Linear(hidden, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 2)
        )
        # Span Detection Head: token -> BIO tag
        self.span_head = nn.Sequential(
            nn.Linear(hidden, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, num_bio_tags)
        )

    def forward(self, input_ids, attention_mask, task='va'):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if task == 'va':
            return self.va_head(outputs.last_hidden_state[:, 0, :])
        elif task == 'span':
            return self.span_head(outputs.last_hidden_state)
        else:
            cls = outputs.last_hidden_state[:, 0, :]
            return self.va_head(cls), self.span_head(outputs.last_hidden_state)

model = ABSAVAModel(MODEL_NAME, NUM_BIO).to(DEVICE)
print(f'Total params:     {sum(p.numel() for p in model.parameters()):,}')
print(f'Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')

# %% [markdown]
# ## 5. Multi-Task Training
# Alternating between:
# - **Span detection** (CrossEntropy loss on BIO tags)
# - **VA regression** (MSE loss on valence/arousal)

# %%
BATCH_SIZE = 16
EPOCHS = 5
LR = 2e-5

span_train_loader = DataLoader(span_train_ds, batch_size=BATCH_SIZE, shuffle=True)
span_val_loader   = DataLoader(span_val_ds, batch_size=BATCH_SIZE, shuffle=False)
va_train_loader   = DataLoader(va_train_ds, batch_size=BATCH_SIZE, shuffle=True)
va_val_loader     = DataLoader(va_val_ds, batch_size=BATCH_SIZE, shuffle=False)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = (len(span_train_loader) + len(va_train_loader)) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer,
    num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

mse_loss_fn = nn.MSELoss()
ce_loss_fn  = nn.CrossEntropyLoss(ignore_index=-100)

print('=' * 65)
print('MULTI-TASK TRAINING on laptop_train.jsonl')
print('=' * 65)

best_val_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()

    # --- Train span detection ---
    span_loss_total = 0
    for batch in span_train_loader:
        ids  = batch['input_ids'].to(DEVICE)
        mask = batch['attention_mask'].to(DEVICE)
        tags = batch['bio_tags'].to(DEVICE)
        logits = model(ids, mask, task='span')  # (B, seq_len, 5)
        # Mask padding tokens
        tags[mask == 0] = -100
        loss = ce_loss_fn(logits.view(-1, NUM_BIO), tags.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        span_loss_total += loss.item()

    # --- Train VA regression ---
    va_loss_total = 0
    for batch in va_train_loader:
        ids  = batch['input_ids'].to(DEVICE)
        mask = batch['attention_mask'].to(DEVICE)
        targets = torch.stack([batch['valence'], batch['arousal']], dim=1).to(DEVICE)
        preds = model(ids, mask, task='va')
        loss = mse_loss_fn(preds, targets)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        va_loss_total += loss.item()

    # --- Validate VA ---
    model.eval()
    val_loss = 0
    val_preds_list, val_targets_list = [], []
    with torch.no_grad():
        for batch in va_val_loader:
            ids  = batch['input_ids'].to(DEVICE)
            mask = batch['attention_mask'].to(DEVICE)
            targets = torch.stack([batch['valence'], batch['arousal']], dim=1).to(DEVICE)
            preds = model(ids, mask, task='va')
            val_loss += mse_loss_fn(preds, targets).item()
            val_preds_list.append(preds.cpu().numpy())
            val_targets_list.append(targets.cpu().numpy())
    val_loss /= len(va_val_loader)
    vp = np.concatenate(val_preds_list)
    vt = np.concatenate(val_targets_list)
    mae_v = np.mean(np.abs(vp[:,0] - vt[:,0]))
    mae_a = np.mean(np.abs(vp[:,1] - vt[:,1]))

    span_avg = span_loss_total / len(span_train_loader)
    va_avg = va_loss_total / len(va_train_loader)
    print(f'Epoch {epoch+1}/{EPOCHS} | Span Loss: {span_avg:.4f} | VA Loss: {va_avg:.4f} | Val Loss: {val_loss:.4f} | MAE_V: {mae_v:.4f} | MAE_A: {mae_a:.4f}')

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'best_model.pt')
        print(f'  -> Best model saved')

print('\nTraining complete!')

# %% [markdown]
# ## 6. Evaluation on Validation Set

# %%
model.load_state_dict(torch.load('best_model.pt', map_location=DEVICE))
model.eval()

# VA evaluation
all_preds, all_targets = [], []
with torch.no_grad():
    for batch in va_val_loader:
        ids  = batch['input_ids'].to(DEVICE)
        mask = batch['attention_mask'].to(DEVICE)
        targets = torch.stack([batch['valence'], batch['arousal']], dim=1).to(DEVICE)
        preds = model(ids, mask, task='va')
        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
vp = np.concatenate(all_preds)
vt = np.concatenate(all_targets)

rmse_v = np.sqrt(mean_squared_error(vt[:,0], vp[:,0]))
rmse_a = np.sqrt(mean_squared_error(vt[:,1], vp[:,1]))
mae_v  = mean_absolute_error(vt[:,0], vp[:,0])
mae_a  = mean_absolute_error(vt[:,1], vp[:,1])
r2_v   = r2_score(vt[:,0], vp[:,0])
r2_a   = r2_score(vt[:,1], vp[:,1])
pear_v = np.corrcoef(vt[:,0], vp[:,0])[0,1]
pear_a = np.corrcoef(vt[:,1], vp[:,1])[0,1]

print('=' * 55)
print('EVALUATION METRICS')
print('=' * 55)
print(f'  {"Metric":<22}{"Valence":>12}{"Arousal":>12}')
print(f'  {"-"*46}')
print(f'  {"MSE":<22}{mean_squared_error(vt[:,0], vp[:,0]):>12.4f}{mean_squared_error(vt[:,1], vp[:,1]):>12.4f}')
print(f'  {"RMSE":<22}{rmse_v:>12.4f}{rmse_a:>12.4f}')
print(f'  {"MAE":<22}{mae_v:>12.4f}{mae_a:>12.4f}')
print(f'  {"R²":<22}{r2_v:>12.4f}{r2_a:>12.4f}')
print(f'  {"Pearson r":<22}{pear_v:>12.4f}{pear_a:>12.4f}')

# Span detection evaluation
span_correct = 0
span_total = 0
with torch.no_grad():
    for batch in span_val_loader:
        ids  = batch['input_ids'].to(DEVICE)
        mask = batch['attention_mask'].to(DEVICE)
        tags = batch['bio_tags'].to(DEVICE)
        logits = model(ids, mask, task='span')
        preds_bio = logits.argmax(dim=-1)
        active = mask.bool()
        span_correct += (preds_bio[active] == tags[active]).sum().item()
        span_total += active.sum().item()

print(f'\n  Span Detection Accuracy: {100*span_correct/span_total:.2f}%')
print('=' * 55)

# %% [markdown]
# ## 7. Inference on test_data.jsonl
# Use the **trained span detector** to extract aspects/opinions, then predict VA.

# %%
def extract_spans_from_text(model, text, tokenizer):
    """Use the trained span detection head to extract aspect and opinion spans."""
    model.eval()
    enc = tokenizer(text, max_length=MAX_LEN, padding='max_length',
                   truncation=True, return_tensors='pt', return_offsets_mapping=True)
    offsets = enc.pop('offset_mapping').squeeze(0).tolist()
    ids  = enc['input_ids'].to(DEVICE)
    mask = enc['attention_mask'].to(DEVICE)

    with torch.no_grad():
        logits = model(ids, mask, task='span')
    preds = logits.argmax(dim=-1).squeeze(0).cpu().tolist()

    # Extract spans from BIO predictions
    aspects = []
    opinions = []
    current_span = []
    current_type = None

    seq_len = mask.sum().item()
    for i in range(1, seq_len - 1):  # skip [CLS] and [SEP]
        tag = preds[i]
        start, end = offsets[i]
        if start == 0 and end == 0:
            continue

        if tag == 1:  # B-ASP
            if current_span and current_type:
                span_text = text[current_span[0]:current_span[1]].strip()
                if span_text:
                    if current_type == 'ASP': aspects.append(span_text)
                    else: opinions.append(span_text)
            current_span = [start, end]
            current_type = 'ASP'
        elif tag == 2 and current_type == 'ASP':  # I-ASP
            current_span[1] = end
        elif tag == 3:  # B-OPN
            if current_span and current_type:
                span_text = text[current_span[0]:current_span[1]].strip()
                if span_text:
                    if current_type == 'ASP': aspects.append(span_text)
                    else: opinions.append(span_text)
            current_span = [start, end]
            current_type = 'OPN'
        elif tag == 4 and current_type == 'OPN':  # I-OPN
            current_span[1] = end
        else:  # O tag
            if current_span and current_type:
                span_text = text[current_span[0]:current_span[1]].strip()
                if span_text:
                    if current_type == 'ASP': aspects.append(span_text)
                    else: opinions.append(span_text)
            current_span = []
            current_type = None

    # Final span
    if current_span and current_type:
        span_text = text[current_span[0]:current_span[1]].strip()
        if span_text:
            if current_type == 'ASP': aspects.append(span_text)
            else: opinions.append(span_text)

    return aspects, opinions

def predict_va(model, text, aspect, opinion):
    """Predict VA scores for a text + aspect + opinion."""
    model.eval()
    combined = f"Aspect: {aspect or 'none'} | Opinion: {opinion or 'none'}"
    enc = tokenizer(text, combined, max_length=MAX_LEN, padding='max_length',
                   truncation=True, return_tensors='pt')
    with torch.no_grad():
        pred = model(enc['input_ids'].to(DEVICE), enc['attention_mask'].to(DEVICE), task='va')
    v, a = pred[0].cpu().numpy()
    return round(float(np.clip(v, 1, 9)), 2), round(float(np.clip(a, 1, 9)), 2)

print('Inference functions ready.')

# %%
# --- Generate predictions on test_data.jsonl ---
model.load_state_dict(torch.load('best_model.pt', map_location=DEVICE))
model.eval()

predictions = []
print(f'Running inference on {len(test_raw)} test sentences...\n')

for idx, item in enumerate(test_raw):
    text = clean_text(item['Text'])

    # Step 1: Extract aspects & opinions using trained span detector
    aspects, opinions = extract_spans_from_text(model, text, tokenizer)

    # Step 2: Form pairs and predict VA
    triplets = []
    if aspects and opinions:
        for asp in aspects:
            # Pair each aspect with nearest opinion (by order)
            opn = opinions[0] if len(opinions) == 1 else opinions[min(aspects.index(asp) if asp in aspects else 0, len(opinions)-1)]
            v, a = predict_va(model, text, asp, opn)
            triplets.append({'Aspect': asp, 'Opinion': opn, 'VA': f'{v:.2f}#{a:.2f}'})
    elif aspects:
        for asp in aspects:
            v, a = predict_va(model, text, asp, '')
            triplets.append({'Aspect': asp, 'Opinion': 'NULL', 'VA': f'{v:.2f}#{a:.2f}'})
    elif opinions:
        for opn in opinions:
            v, a = predict_va(model, text, '', opn)
            triplets.append({'Aspect': 'NULL', 'Opinion': opn, 'VA': f'{v:.2f}#{a:.2f}'})
    else:
        # No spans detected — predict VA for the whole sentence
        v, a = predict_va(model, text, '', '')
        triplets.append({'Aspect': 'NULL', 'Opinion': 'NULL', 'VA': f'{v:.2f}#{a:.2f}'})

    predictions.append({'ID': item['ID'], 'Text': item['Text'], 'Triplets': triplets})

    if (idx + 1) % 500 == 0:
        print(f'  Processed {idx+1}/{len(test_raw)}...')

with open('test_predictions.json', 'w', encoding='utf-8') as f:
    json.dump(predictions, f, indent=2, ensure_ascii=False)

print(f'\n✅ {len(predictions)} predictions saved to test_predictions.json')

# %% [markdown]
# ## 8. Display All Test Predictions

# %%
print('=' * 90)
print('PREDICTIONS ON test_data.jsonl')
print('=' * 90)

for i, r in enumerate(predictions):
    print(f'\n[{i+1}] ID: {r["ID"]}')
    print(f'    Text: {r["Text"]}')
    for t in r['Triplets']:
        va = t['VA'].split('#')
        v, a = float(va[0]), float(va[1])
        sent = 'Positive' if v >= 6.5 else ('Negative' if v <= 4.5 else 'Neutral')
        inten = 'High' if a >= 7.0 else ('Low' if a <= 4.5 else 'Medium')
        print(f'    -> Aspect: {t["Aspect"]:<20} Opinion: {t["Opinion"]:<15} VA: {t["VA"]}  [{sent}, {inten} intensity]')

total_t = sum(len(r['Triplets']) for r in predictions)
print(f'\n{"="*90}')
print(f'Total: {len(predictions)} sentences, {total_t} triplets')

# %% [markdown]
# ## 9. Test Prediction Analysis

# %%
print('=' * 60)
print('TEST PREDICTION ANALYSIS')
print('=' * 60)

tv, ta, t_asp, t_opn, t_sent = [], [], [], [], []
for r in predictions:
    for t in r['Triplets']:
        va = t['VA'].split('#')
        v, a = float(va[0]), float(va[1])
        tv.append(v); ta.append(a)
        t_asp.append(t['Aspect']); t_opn.append(t['Opinion'])
        t_sent.append('Positive' if v >= 6.5 else ('Negative' if v <= 4.5 else 'Neutral'))

total = len(tv)
af = sum(1 for a in t_asp if a != 'NULL')
of_ = sum(1 for o in t_opn if o != 'NULL')
bf = sum(1 for a, o in zip(t_asp, t_opn) if a != 'NULL' and o != 'NULL')

print(f'\nSentences: {len(predictions)}, Triplets: {total}, Avg/sent: {total/len(predictions):.2f}')
print(f'\nVA Distribution:')
print(f'  Valence — mean: {np.mean(tv):.3f}, std: {np.std(tv):.3f}, range: [{min(tv):.2f}, {max(tv):.2f}]')
print(f'  Arousal — mean: {np.mean(ta):.3f}, std: {np.std(ta):.3f}, range: [{min(ta):.2f}, {max(ta):.2f}]')

print(f'\nSentiment Distribution:')
for s in ['Positive', 'Neutral', 'Negative']:
    c = t_sent.count(s)
    print(f'  {s:<12}: {c:>5} ({100*c/total:.1f}%)')

print(f'\nExtraction Coverage:')
print(f'  With aspect:  {af}/{total} ({100*af/total:.1f}%)')
print(f'  With opinion: {of_}/{total} ({100*of_/total:.1f}%)')
print(f'  With both:    {bf}/{total} ({100*bf/total:.1f}%)')

print(f'\nTop 10 Extracted Aspects:')
for a, c in Counter(x for x in t_asp if x != 'NULL').most_common(10):
    print(f'  {a:<25}: {c}')

print(f'\nTop 10 Extracted Opinions:')
for o, c in Counter(x for x in t_opn if x != 'NULL').most_common(10):
    print(f'  {o:<25}: {c}')

print('\n' + '=' * 60)


