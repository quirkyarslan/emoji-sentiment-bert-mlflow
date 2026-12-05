# %% [markdown]
# # Notebook 02 – BERT-base fine-tuning (runs on Kaggle, GPU T4)
#
# Paper: Khan, Majumdar & Mondal, *Sentiment analysis of emoji fused reviews using machine learning and BERT*,
# Scientific Reports 15:7538 (2025).
#
# This notebook fine-tunes `bert-base-uncased` for 3-class sentiment (negative / neutral / positive) on the
# Twitter US Airline Sentiment dataset, using the text produced by Notebook 01 for each variant:
#
# | Run | Emoji handling | Data augmentation (oversampling) |
# |---|---|---|
# | `BERT_V1` | removed (Variant I) | none |
# | `BERT_V1_aug` | removed | train split only (ablation: augmentation without emojis) |
# | `BERT_V2` | in-built emoji dictionary (Variant II) | train split only |
# | `BERT_V3` | EMOJIXT-R sentiment dictionary (Variant III) | train split only |
# | `BERT_V2_leak` | in-built dictionary | whole dataset **before** splitting (ablation) |
# | `BERT_V3_leak` | EMOJIXT-R | whole dataset **before** splitting (ablation) |
#
# Hyper-parameters are the paper's: input length 80, batch size 16, 10 epochs, learning rate 3e-5, Adam.
# Split 80:10:10 (train / validation / test), stratified, seed 42, identical for every run.
# SMOTE cannot be applied to raw text, so the BERT runs balance the classes by random oversampling of the
# minority classes (duplicating tweets), which is the text-level equivalent.
#
# Results (history per epoch, test metrics, confusion matrices) are written to `/kaggle/working/results/`
# and the best non-leaking model to `/kaggle/working/best_model/`. Notebook 03 (local) logs all of it to MLflow.

# %%
import glob, json, os, random, time, shutil
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

CFG = dict(model_name="bert-base-uncased", max_len=80, batch_size=16, epochs=10, lr=3e-5,
           optimizer="Adam", weight_decay=0.0, seed=42, split="80:10:10", fp16=True)
LABELS = ["negative", "neutral", "positive"]
L2I = {l: i for i, l in enumerate(LABELS)}
OUT = "/kaggle/working/results"
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# %%
csv = glob.glob("/kaggle/input/**/tweets_variants.csv", recursive=True)[0]
df = pd.read_csv(csv, keep_default_na=False)
df["y"] = df["label"].map(L2I)
print(df.shape, df["label"].value_counts().to_dict())
df.head()

# %%
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def oversample(d, seed):
    """Randomly duplicate minority-class rows until every class has as many rows as the majority."""
    n = d["y"].value_counts().max()
    parts = [g.sample(n, replace=len(g) < n, random_state=seed) if len(g) < n else g for _, g in d.groupby("y")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def split_801010(d, seed):
    tr, rest = train_test_split(d, test_size=0.2, stratify=d["y"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["y"], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


tok = AutoTokenizer.from_pretrained(CFG["model_name"])


def encode(texts):
    return tok(list(texts), max_length=CFG["max_len"], padding="max_length", truncation=True, return_tensors="pt")


def loader(d, col, shuffle):
    enc = encode(d[col])
    ds = torch.utils.data.TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(d["y"].values))
    return torch.utils.data.DataLoader(ds, batch_size=CFG["batch_size"], shuffle=shuffle, num_workers=2)


@torch.no_grad()
def evaluate(model, dl):
    model.eval()
    loss_sum, n, preds, ys = 0.0, 0, [], []
    for ids, mask, y in dl:
        ids, mask, y = ids.to(DEV), mask.to(DEV), y.to(DEV)
        with torch.autocast("cuda", dtype=torch.float16, enabled=CFG["fp16"]):
            out = model(input_ids=ids, attention_mask=mask, labels=y)
        loss_sum += out.loss.item() * len(y); n += len(y)
        preds.append(out.logits.argmax(-1).cpu()); ys.append(y.cpu())
    return loss_sum / n, torch.cat(preds).numpy(), torch.cat(ys).numpy()


def metrics(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    m = {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
         "weighted_f1": f1_score(y, p, average="weighted")}
    for i, l in enumerate(LABELS):
        m[f"precision_{l}"], m[f"recall_{l}"], m[f"f1_{l}"], m[f"support_{l}"] = pr[i], rc[i], f1[i], int(sup[i])
    return {k: float(v) for k, v in m.items()}, confusion_matrix(y, p, labels=[0, 1, 2]).tolist()

# %%
def run(name, col, augment):
    """augment: 'none' | 'train' (oversample train split only) | 'before_split' (oversample whole data first)."""
    set_seed(CFG["seed"])
    if augment == "before_split":
        tr, va, te = split_801010(oversample(df, CFG["seed"]), CFG["seed"])
    else:
        tr, va, te = split_801010(df, CFG["seed"])
        if augment == "train":
            tr = oversample(tr, CFG["seed"])
    print(f"\n=== {name}: col={col} augment={augment} train={len(tr)} val={len(va)} test={len(te)} "
          f"train classes={tr['y'].value_counts().sort_index().tolist()}")
    dl_tr, dl_va, dl_te = loader(tr, col, True), loader(va, col, False), loader(te, col, False)

    model = AutoModelForSequenceClassification.from_pretrained(CFG["model_name"], num_labels=3).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=CFG["fp16"])
    hist, best_acc, best_state, best_epoch, t0 = [], -1, None, 0, time.time()
    for ep in range(1, CFG["epochs"] + 1):
        model.train()
        loss_sum, correct, n = 0.0, 0, 0
        for ids, mask, y in dl_tr:
            ids, mask, y = ids.to(DEV), mask.to(DEV), y.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=CFG["fp16"]):
                out = model(input_ids=ids, attention_mask=mask, labels=y)
            scaler.scale(out.loss).backward()
            scaler.step(opt); scaler.update()
            loss_sum += out.loss.item() * len(y); n += len(y)
            correct += (out.logits.argmax(-1) == y).sum().item()
        va_loss, va_p, va_y = evaluate(model, dl_va)
        h = dict(epoch=ep, train_loss=loss_sum / n, train_acc=correct / n,
                 val_loss=va_loss, val_acc=accuracy_score(va_y, va_p), minutes=(time.time() - t0) / 60)
        hist.append(h)
        print({k: round(v, 4) for k, v in h.items()})
        if h["val_acc"] > best_acc:
            best_acc, best_epoch = h["val_acc"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)                 # model with the best validation accuracy
    te_loss, te_p, te_y = evaluate(model, dl_te)
    test_m, cm = metrics(te_y, te_p)
    # last-epoch model is not kept; report which epoch was selected
    leak = int(te[col].isin(set(tr[col])).sum())     # test tweets whose exact text also appears in train
    res = dict(run=name, text_column=col, augment=augment, config=CFG, history=hist, best_epoch=best_epoch,
               best_val_acc=best_acc, test_loss=te_loss, test=test_m, confusion_matrix=cm, labels=LABELS,
               sizes=dict(train=len(tr), val=len(va), test=len(te)), test_rows_seen_in_train=leak,
               train_minutes=(time.time() - t0) / 60)
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(f"{name}: best epoch {best_epoch}, val acc {best_acc:.4f}, TEST acc {test_m['accuracy']:.4f}, "
          f"macro F1 {test_m['macro_f1']:.4f}, test rows also in train: {leak}")
    return model, res

# %%
RUNS = [("BERT_V1", "bert_I", "none"), ("BERT_V2", "bert_II", "train"), ("BERT_V3", "bert_III", "train"),
        ("BERT_V1_aug", "bert_I", "train"), ("BERT_V2_leak", "bert_II", "before_split"),
        ("BERT_V3_leak", "bert_III", "before_split")]
summary, best = [], (-1, None)
for name, col, aug in RUNS:
    model, res = run(name, col, aug)
    summary.append(dict(run=name, best_epoch=res["best_epoch"], val_acc=res["best_val_acc"], **res["test"]))
    # keep the best model of the honest (non-leaking) runs, chosen on VALIDATION accuracy
    if aug != "before_split" and res["best_val_acc"] > best[0]:
        best = (res["best_val_acc"], name)
        shutil.rmtree("/kaggle/working/best_model", ignore_errors=True)
        model.half().save_pretrained("/kaggle/working/best_model")
        tok.save_pretrained("/kaggle/working/best_model")
        with open("/kaggle/working/best_model/run.txt", "w") as f:
            f.write(name)
    del model; torch.cuda.empty_cache()

pd.DataFrame(summary).to_csv(f"{OUT}/summary.csv", index=False)
print("best model:", best)
pd.DataFrame(summary).round(4)
