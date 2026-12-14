"""
Fine-tune AraBERT for the two tasks (offensive, hate) and save the models used by the platform.

Run from the project root:   python src/train_arabert.py            (GPU strongly recommended)
Options:                     python src/train_arabert.py --seed 43  (another run, for the mean/std)

Same settings as notebooks/02_colab_pipeline.ipynb, fixed in advance (no tuning on the dev set):
aubmindlab/bert-base-arabertv02-twitter, 3 epochs, lr 2e-5, batch 16, max length 96,
class-weighted cross-entropy (the hate class is only ~11% of the tweets).

Outputs:
  models/arabert_off/, models/arabert_hs/        fine-tuned models + tokenizer (first seed only)
  results/preds_arabert_<task>_s<seed>.csv       dev predictions, read by src/evaluate.py
"""
import argparse
import os
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # optional hub kernels are not needed for BERT
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup, set_seed)

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "aubmindlab/bert-base-arabertv02-twitter"
EPOCHS, LR, BATCH, MAX_LEN = 3, 2e-5, 16, 96

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tasks", nargs="+", default=["off", "hs"])
ap.add_argument("--no-save", action="store_true", help="do not overwrite models/ (extra seeds)")
ap.add_argument("--limit", type=int, default=0, help="quick test on the first N tweets only")
args = ap.parse_args()
if args.limit:
    EPOCHS = 1

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

train = pd.read_csv(ROOT / "data" / "processed" / "train_clean.csv")
dev = pd.read_csv(ROOT / "data" / "processed" / "dev_clean.csv")
if args.limit:
    train, dev = train.head(args.limit), dev.head(args.limit)
for df in (train, dev):
    df["clean"] = df["clean"].fillna("").astype(str)

tok = AutoTokenizer.from_pretrained(MODEL_ID)
collate = DataCollatorWithPadding(tok)


def encode(texts, labels):
    enc = tok(list(texts), truncation=True, max_length=MAX_LEN)
    return [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": int(labels[i])}
            for i in range(len(labels))]


@torch.no_grad()
def predict(model, data):
    model.eval()
    out = []
    for b in DataLoader(data, batch_size=64, collate_fn=collate):
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(**b).logits.float().argmax(-1).cpu().numpy())
    return np.concatenate(out)


for task in args.tasks:
    t0 = time.time()
    set_seed(args.seed)
    ds_train = encode(train["clean"], train[task].values)
    ds_dev = encode(dev["clean"], dev[task].values)
    counts = np.bincount(train[task].values, minlength=2)
    weights = torch.tensor(len(train) / (2 * counts), dtype=torch.float, device=device)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=2, use_kernels=False).to(device)
    loader = DataLoader(ds_train, batch_size=BATCH, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(args.seed))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * len(loader)
    sched = get_linear_schedule_with_warmup(opt, 0, steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        for step, b in enumerate(loader):
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop("labels")
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**b).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=weights)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
            if step % 100 == 0:
                print(f"  {task} epoch {epoch + 1}/{EPOCHS} step {step}/{len(loader)} loss {loss.item():.4f}", flush=True)
        print(f"{task} epoch {epoch + 1} mean loss {total / len(loader):.4f}")
        model.train()

    pred = predict(model, ds_dev)
    f1 = f1_score(dev[task], pred, average="macro")
    print(f"==> arabert | {task} | seed {args.seed} | dev macro-F1 {f1:.4f} | {time.time() - t0:.0f}s")
    pd.DataFrame({"id": dev["id"], "y_true": dev[task], "y_pred": pred}).to_csv(
        ROOT / "results" / f"preds_arabert_{task}_s{args.seed}.csv", index=False)

    if not args.no_save:
        d = ROOT / "models" / f"arabert_{task}"
        model.to(torch.float16).save_pretrained(d)   # half precision: 270 MB instead of 540 MB
        tok.save_pretrained(d)
        print("saved", d)
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
