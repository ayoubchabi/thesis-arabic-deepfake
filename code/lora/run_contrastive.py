"""
Contrastive Learning + Domain Adversarial Training.

Combines three literature-backed techniques:
  1. Multi-level contrastive learning [DeTeCtive, Guo et al. 2024 NeurIPS]
  2. Domain-adversarial training [EAGLE, Bhattacharjee et al. 2024]
  3. Supervised contrastive loss [SupCon, Khosla et al. 2020]

Architecture:
  - Encoder: AraBERT + LoRA (shared)
  - Head 1: Classification head (AI vs Human, CE loss)
  - Head 2: Projection head (128-dim, L2 normalized, for SupCon)
  - Head 3: Domain classifier (low/med/high, with Gradient Reversal, for EAGLE)

Loss: L = alpha * CE + beta * SupCon + gamma * domain_adv
  alpha=0.5, beta=0.3, gamma=0.2

Usage:
    python run_contrastive.py
"""
import sys, os, json, warnings, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback, set_seed
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_CHOICES, DATASET_TEMPS, TEMP_KEYS,
    DATA_DIR, RESULTS_DIR,
    SEED, SEEDS, MAX_LEN, NUM_LABELS, BATCH_SIZE_TRAIN, BATCH_SIZE_EVAL,
    WARMUP_RATIO, LOGGING_STEPS,
    DATALOADER_NUM_WORKERS,
)
from data_loader import load_dataset, document_level_split
from run_safe import SafeState, ExperimentResult, log_experiment, atomic_run


LR = 1e-4
WD = 0.1
EPOCHS = 5
ALPHA, BETA, GAMMA = 0.5, 0.3, 0.2
PROJ_DIM = 128
TEMP_CONTRAST = 0.1


class GradientReversal(torch.autograd.Function):
    """Gradient Reversal Layer [Ganin & Lempitsky 2015] — used by EAGLE"""
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class ContrastiveModel(nn.Module):
    """AraBERT + LoRA encoder with 3 heads: classification, projection, domain"""
    def __init__(self, base_model, proj_dim=PROJ_DIM):
        super().__init__()
        self.encoder = base_model
        hidden = base_model.config.hidden_size
        self.projection = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, proj_dim),
        )
        self.domain_classifier = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )
        self.grl_lambda = 0.1

    def forward(self, input_ids, attention_mask, labels=None, temp_labels=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                output_hidden_states=True)
        logits = outputs.logits
        cls_vec = outputs.hidden_states[-1][:, 0, :]

        proj = F.normalize(self.projection(cls_vec), dim=-1)

        grl = GradientReversal.apply(cls_vec, self.grl_lambda)
        domain_logits = self.domain_classifier(grl)

        return logits, proj, domain_logits


def load_triple_temp_data():
    """Load segments from all 3 temps with temp_source labels."""
    all_rows = []
    for key in TEMP_KEYS:
        path = DATA_DIR / DATASET_TEMPS[key]["file"]
        _, df = load_dataset(path)
        _, val_df, test_df = document_level_split(df)
        for split_name, sdf in [("val", val_df), ("test", test_df)]:
            for _, row in sdf.iterrows():
                all_rows.append({
                    "text": row["text"], "label_int": row["label_int"],
                    "doc_id": row["doc_id"], "temp_source": key, "split": split_name,
                })
    return pd.DataFrame(all_rows)


def run_contrastive_experiment(device, seed=SEED):
    print(f"\n{'='*70}")
    print(f"  Contrastive + Domain Adversarial Training  [seed={seed}]")
    print(f"  alpha={ALPHA}, beta={BETA}, gamma={GAMMA}")
    print(f"  Epochs={EPOCHS} | LR={LR} | WD={WD}")
    print(f"  [DeTeCtive-style multi-level contrastive + EAGLE-style domain adv]")
    print(f"{'='*70}")

    set_seed(seed)

    hf_name = MODEL_CHOICES["arabert"]
    meta_df = load_triple_temp_data()
    val_df = meta_df[meta_df["split"] == "val"].reset_index(drop=True)
    test_df = meta_df[meta_df["split"] == "test"].reset_index(drop=True)

    temp_to_int = {"low": 0, "medium": 1, "high": 2}
    val_df["temp_int"] = val_df["temp_source"].map(temp_to_int)
    test_df["temp_int"] = test_df["temp_source"].map(temp_to_int)

    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    def tokenize_fn(examples):
        return tokenizer(examples["text"], padding="max_length",
                         truncation=True, max_length=MAX_LEN)

    ds_val = Dataset.from_pandas(val_df[["text", "label_int", "temp_int"]]
                                  .rename(columns={"label_int": "labels", "temp_int": "temp_labels"}))
    ds_test = Dataset.from_pandas(test_df[["text", "label_int", "temp_int"]]
                                   .rename(columns={"label_int": "labels", "temp_int": "temp_labels"}))
    ds_val = ds_val.map(tokenize_fn, batched=True, batch_size=64)
    ds_test = ds_test.map(tokenize_fn, batched=True, batch_size=64)
    ds_val.set_format("torch", columns=["input_ids", "attention_mask", "labels", "temp_labels"])
    ds_test.set_format("torch", columns=["input_ids", "attention_mask", "labels", "temp_labels"])

    base = AutoModelForSequenceClassification.from_pretrained(
        hf_name, num_labels=NUM_LABELS,
        id2label={0: "Human", 1: "AI"}, label2id={"Human": 0, "AI": 1},
    )
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=8,
        lora_alpha=16, lora_dropout=0.1,
        target_modules=["query", "value"], bias="none",
    )
    base = get_peft_model(base, peft_config)
    model = ContrastiveModel(base).to(device)
    model.encoder.print_trainable_parameters()

    train_labels = np.concatenate([
        (load_dataset(DATA_DIR / DATASET_TEMPS[k]["file"])[1]["label_int"].values)
        for k in TEMP_KEYS
    ])
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_labels)
    cw = torch.tensor(weights, dtype=torch.float).to(device)

    def supcon_loss(features, labels):
        """Supervised contrastive loss [Khosla et al. 2020]"""
        batch_size = features.shape[0]
        labels = labels.unsqueeze(1)
        mask = torch.eq(labels, labels.T).float().to(features.device)
        similarity = features @ features.T / TEMP_CONTRAST
        exp_sim = torch.exp(similarity)
        exp_sim = exp_sim - torch.diag(torch.diag(exp_sim))
        mask = mask - torch.eye(batch_size, device=features.device)
        pos = (exp_sim * mask).sum(dim=1)
        neg = exp_sim.sum(dim=1)
        loss = -torch.log(pos / (neg + 1e-8) + 1e-8)
        return loss.mean()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        n_batches = 0

        temp_keys = TEMP_KEYS
        batch_dfs = []
        for k in temp_keys:
            path = DATA_DIR / DATASET_TEMPS[k]["file"]
            _, df = load_dataset(path)
            tr, _, _ = document_level_split(df)
            tr["temp_source"] = k
            batch_dfs.append(tr)
        train_df = pd.concat(batch_dfs, ignore_index=True)
        train_df["temp_int"] = train_df["temp_source"].map(temp_to_int)
        train_df = train_df.sample(frac=1, random_state=seed+epoch).reset_index(drop=True)

        for i in range(0, len(train_df), BATCH_SIZE_TRAIN):
            batch = train_df.iloc[i:i+BATCH_SIZE_TRAIN]
            enc = tokenizer(batch["text"].tolist(), padding=True, truncation=True,
                           max_length=MAX_LEN, return_tensors="pt").to(device)
            lbls = torch.tensor(batch["label_int"].values, device=device)
            tlbls = torch.tensor(batch["temp_int"].values, device=device)

            optimizer.zero_grad()
            if scaler:
                with torch.cuda.amp.autocast():
                    logits, proj, domain_logits = model(enc["input_ids"], enc["attention_mask"])
                    loss_ce = nn.CrossEntropyLoss(weight=cw)(logits, lbls)
                    loss_sc = supcon_loss(proj, lbls)
                    loss_da = nn.CrossEntropyLoss()(domain_logits, tlbls)
                    loss = ALPHA * loss_ce + BETA * loss_sc + GAMMA * loss_da
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, proj, domain_logits = model(enc["input_ids"], enc["attention_mask"])
                loss_ce = nn.CrossEntropyLoss(weight=cw)(logits, lbls)
                loss_sc = supcon_loss(proj, lbls)
                loss_da = nn.CrossEntropyLoss()(domain_logits, tlbls)
                loss = ALPHA * loss_ce + BETA * loss_sc + GAMMA * loss_da
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches if n_batches > 0 else 0
        print(f"  Epoch {epoch+1}/{EPOCHS}: loss={avg_loss:.4f}")

        # Val
        model.eval()
        all_preds, all_true, all_domains = [], [], []
        with torch.no_grad():
            for j in range(0, len(ds_val), BATCH_SIZE_EVAL):
                batch = ds_val[j:j+BATCH_SIZE_EVAL]
                inp = {k: batch[k].to(device) for k in ["input_ids", "attention_mask"]}
                lbls = batch["labels"].to(device)
                logits, _, domain_logits = model(**inp)
                all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
                all_true.extend(lbls.cpu().numpy())
                all_domains.extend(torch.argmax(domain_logits, dim=-1).cpu().numpy())
        val_f1 = f1_score(all_true, all_preds, pos_label=1, zero_division=0)
        dom_acc = accuracy_score(val_df["temp_int"].values[:len(all_domains)], all_domains)
        print(f"  Val F1-AI={val_f1*100:.2f}% | Domain-acc={dom_acc*100:.1f}%")

    # Test
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for j in range(0, len(ds_test), BATCH_SIZE_EVAL):
            batch = ds_test[j:j+BATCH_SIZE_EVAL]
            inp = {k: batch[k].to(device) for k in ["input_ids", "attention_mask"]}
            logits, _, _ = model(**inp)
            all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            all_true.extend(batch["labels"].cpu().numpy())
    test_f1 = f1_score(all_true, all_preds, pos_label=1, zero_division=0)
    test_acc = accuracy_score(all_true, all_preds)

    # Per-temp F1
    for tk in TEMP_KEYS:
        mask = test_df["temp_source"] == tk
        if mask.sum() > 0:
            p = np.array(all_preds)[mask.values]
            t = np.array(all_true)[mask.values]
            f1_t = f1_score(t, p, pos_label=1, zero_division=0)
            print(f"  Test [{tk}]: F1-AI={f1_t*100:.2f}%")

    # Save checkpoint for XAI
    save_path = RESULTS_DIR / f"ckpt_contrastive_arabert_seed{seed}"
    save_path.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(str(save_path))
    print(f"  Saved checkpoint to {save_path}")

    del model; gc.collect(); torch.cuda.empty_cache()
    return {
        "model": "arabert", "config": "contrastive_eagle_detect", "seed": seed,
        "test_accuracy": round(test_acc, 4), "test_f1_ai": round(test_f1, 4),
        "n_epochs": EPOCHS,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    state = SafeState("contrastive")
    state.load()
    results = ExperimentResult(RESULTS_DIR / "contrastive_results.csv")

    for seed in SEEDS:
        item_id = f"contrastive_arabert_seed{seed}"
        if state.is_done(item_id):
            print(f"[SKIP] {item_id}")
            continue
        r = run_contrastive_experiment(device, seed)
        results.append(**r)
        results.save()
        state.mark_completed(item_id)
        state.save()

    print(f"\nDone! Results: {RESULTS_DIR / 'contrastive_results.csv'}")


if __name__ == "__main__":
    atomic_run(main, "run_contrastive")
