"""
Mixed-Temperature LoRA: train on ALL 3 temperature datasets combined.

Rationale: seeing all temperature patterns should improve cross-temp generalization.
Tests the hypothesis: more diverse data → more robust features.

Evaluates on each temperature's test set separately to measure cross-temp F1.

Usage:
    python run_mixed_temp.py
"""
import sys, os, json, warnings, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback, set_seed
)
from datasets import Dataset, concatenate_datasets
from peft import LoraConfig, get_peft_model, TaskType

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    MODEL_CHOICES, DATASET_TEMPS, TEMP_KEYS,
    DATA_DIR, RESULTS_DIR,
    SEED, SEEDS, MAX_LEN, NUM_LABELS, BATCH_SIZE_TRAIN, BATCH_SIZE_EVAL,
    WARMUP_RATIO, EARLY_STOP_PATIENCE, LOGGING_STEPS,
    LORA_CONFIGS, LORA_EPOCHS, DATALOADER_NUM_WORKERS,
)
from data_loader import load_dataset, document_level_split
from run_safe import SafeState, ExperimentResult, log_experiment, atomic_run


def load_and_split_all_temps(seed=SEED):
    """Load all 3 temps, split each, then concatenate train/val/test across temps."""
    all_train, all_val, all_test = [], [], []
    for key in TEMP_KEYS:
        path = DATA_DIR / DATASET_TEMPS[key]["file"]
        _, df = load_dataset(path)
        tr, va, te = document_level_split(df, seed=seed)
        tr["temp_source"] = key
        va["temp_source"] = key
        te["temp_source"] = key
        all_train.append(tr)
        all_val.append(va)
        all_test.append(te)

    train_df = pd.concat(all_train, ignore_index=True)
    val_df = pd.concat(all_val, ignore_index=True)
    test_dfs = {key: te for key, te in zip(TEMP_KEYS, all_test)}
    return train_df, val_df, test_dfs


def run_mixed_experiment(model_key, lora_cfg, device, seed=SEED):
    hf_name = MODEL_CHOICES[model_key]
    suffix = f"mixed_{model_key}_{lora_cfg['name']}_seed{seed}"

    print(f"\n{'='*70}")
    print(f"  {suffix}")
    print(f"  Mixed-temperature training (low + medium + high combined)")
    print(f"  LoRA r={lora_cfg['r']} | LR={lora_cfg['lr']} | seed={seed}")
    print(f"{'='*70}")

    set_seed(seed)
    train_df, val_df, test_dfs = load_and_split_all_temps(seed)

    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    def tokenize_fn(examples):
        return tokenizer(examples["text"], padding="max_length",
                         truncation=True, max_length=MAX_LEN)

    ds_train = Dataset.from_pandas(train_df[["text", "label_int"]].rename(columns={"label_int": "labels"}))
    ds_val = Dataset.from_pandas(val_df[["text", "label_int"]].rename(columns={"label_int": "labels"}))
    ds_train = ds_train.map(tokenize_fn, batched=True, batch_size=64)
    ds_val = ds_val.map(tokenize_fn, batched=True, batch_size=64)
    ds_train.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    ds_val.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name, num_labels=NUM_LABELS,
        id2label={0: "Human", 1: "AI"}, label2id={"Human": 0, "AI": 1},
    )
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"], lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"], bias="none",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    model.to(device)

    train_labels = train_df["label_int"].values
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_labels)
    cw = torch.tensor(weights, dtype=torch.float).to(device)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = nn.CrossEntropyLoss(weight=cw)(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, preds),
                "f1_ai": f1_score(labels, preds, pos_label=1, zero_division=0),
                "f1_human": f1_score(labels, preds, pos_label=0, zero_division=0)}

    n_steps = (len(ds_train) // BATCH_SIZE_TRAIN) * LORA_EPOCHS
    warmup = int(WARMUP_RATIO * n_steps)

    args = TrainingArguments(
        output_dir=str(RESULTS_DIR / f"ckpt_{suffix}"),
        evaluation_strategy="epoch", save_strategy="epoch",
        learning_rate=lora_cfg["lr"],
        per_device_train_batch_size=BATCH_SIZE_TRAIN,
        per_device_eval_batch_size=BATCH_SIZE_EVAL,
        num_train_epochs=LORA_EPOCHS,
        weight_decay=lora_cfg["wd"],
        warmup_steps=warmup,
        lr_scheduler_type="cosine",
        load_best_model_at_end=True,
        metric_for_best_model="f1_ai",
        greater_is_better=True,
        logging_steps=LOGGING_STEPS,
        seed=seed, fp16=torch.cuda.is_available(),
        report_to="none", save_total_limit=1,
        dataloader_num_workers=DATALOADER_NUM_WORKERS,
    )

    trainer = WeightedTrainer(
        model=model, args=args,
        train_dataset=ds_train, eval_dataset=ds_val,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()

    results_row = {"model": model_key, "dataset": "mixed", "config": lora_cfg["name"],
                   "seed": seed, "lora_r": lora_cfg["r"]}

    for temp_key in TEMP_KEYS:
        test_df = test_dfs[temp_key]
        ds_test = Dataset.from_pandas(test_df[["text", "label_int"]].rename(columns={"label_int": "labels"}))
        ds_test = ds_test.map(tokenize_fn, batched=True, batch_size=64)
        ds_test.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

        preds = trainer.predict(ds_test)
        y_pred = np.argmax(preds.predictions, axis=-1)
        y_true = test_df["label_int"].values
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

        print(f"  Test [{temp_key}]: Acc={acc*100:.2f}%  F1-AI={f1*100:.2f}%")
        results_row[f"test_acc_{temp_key}"] = round(acc, 4)
        results_row[f"test_f1_{temp_key}"] = round(f1, 4)

    del model, trainer; gc.collect(); torch.cuda.empty_cache()
    return results_row


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    state = SafeState("mixed_lora")
    state.load()
    results = ExperimentResult(RESULTS_DIR / "lora_mixed_results.csv")

    for lora_cfg in LORA_CONFIGS:
        for seed in SEEDS:
            item_id = f"mixed_arabert_{lora_cfg['name']}_seed{seed}"
            if state.is_done(item_id):
                print(f"[SKIP] {item_id}")
                continue
            try:
                r = run_mixed_experiment("arabert", lora_cfg, device, seed)
                results.append(**r)
                results.save()
                state.mark_completed(item_id)
                state.save()
            except Exception as e:
                import traceback
                print(f"[ERROR] {item_id}: {e}"); print(traceback.format_exc()[-1500:])
                log_experiment("mixed_lora", "failed", f"{item_id}: {e}")

    results.save()
    print(f"\nDone! Results: {RESULTS_DIR / 'lora_mixed_results.csv'}")


if __name__ == "__main__":
    atomic_run(main, "run_mixed_temp")
