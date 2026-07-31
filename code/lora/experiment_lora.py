"""
LoRA Fine-Tuning with anti-overfitting techniques:
  - Lower LR (1e-4) + higher weight decay (0.1) [Sun et al. 2019]
  - Cosine LR scheduler [Sun et al. 2019]
  - Gradual unfreezing (ULMFiT-style) [Howard & Ruder 2018]
  - Early stopping patience=2

Usage:
    python experiment_lora.py
    python experiment_lora.py --model arabert --temps low,medium,high
"""
import sys, os, json, argparse, warnings, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback, TrainerCallback, set_seed
)
from datasets import Dataset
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


class GradualUnfreezeCallback(TrainerCallback):
    """ULMFiT-style gradual unfreezing [Howard & Ruder 2018]"""
    def __init__(self, model, freeze_first_epoch=True):
        self.model = model
        self.freeze_first_epoch = freeze_first_epoch

    def on_epoch_begin(self, args, state, control, **kwargs):
        epoch = state.epoch if state.epoch is not None else 0
        if not self.freeze_first_epoch or epoch > 0:
            for param in self.model.parameters():
                param.requires_grad = True
            return
        for name, param in self.model.named_parameters():
            if any(layer in name for layer in ["embedding", "layer.0", "layer.1", "layer.2", "layer.3", "layer.4", "layer.5"]):
                param.requires_grad = False


def run_lora_experiment(model_key, dataset_key, lora_cfg, device, seed=SEED):
    hf_name = MODEL_CHOICES[model_key]
    dataset_path = DATA_DIR / DATASET_TEMPS[dataset_key]["file"]
    suffix = f"lora_{model_key}_{dataset_key}_{lora_cfg['name']}_seed{seed}"

    print(f"\n{'='*70}")
    print(f"  {suffix}")
    print(f"  Model: {hf_name} | LoRA r={lora_cfg['r']} | alpha={lora_cfg['lora_alpha']} | "
          f"dropout={lora_cfg['lora_dropout']} | LR={lora_cfg['lr']} | WD={lora_cfg['wd']}")
    print(f"{'='*70}")

    set_seed(seed)

    _, df = load_dataset(dataset_path)
    train_df, val_df, test_df = document_level_split(df, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    def tokenize_fn(examples):
        return tokenizer(examples["text"], padding="max_length",
                         truncation=True, max_length=MAX_LEN)

    datasets_dict = {}
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        ds = Dataset.from_pandas(
            split_df[["text", "label_int"]].rename(columns={"label_int": "labels"})
        )
        ds = ds.map(tokenize_fn, batched=True, batch_size=64)
        ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        datasets_dict[name] = ds

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_name, num_labels=NUM_LABELS,
        id2label={0: "Human", 1: "AI"},
        label2id={"Human": 0, "AI": 1},
    )

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = round(trainable_params / total_params * 100, 2)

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
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_ai": f1_score(labels, preds, pos_label=1, zero_division=0),
            "f1_human": f1_score(labels, preds, pos_label=0, zero_division=0),
        }

    freeze_cb = GradualUnfreezeCallback(model)

    n_steps = (len(datasets_dict["train"]) // BATCH_SIZE_TRAIN) * LORA_EPOCHS
    warmup = int(WARMUP_RATIO * n_steps)
    use_fp16 = torch.cuda.is_available()

    args = TrainingArguments(
        output_dir=str(RESULTS_DIR / f"ckpt_{suffix}"),
        evaluation_strategy="epoch",
        save_strategy="epoch",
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
        seed=seed,
        fp16=use_fp16,
        report_to="none",
        save_total_limit=1,
        dataloader_num_workers=DATALOADER_NUM_WORKERS,
    )

    trainer = WeightedTrainer(
        model=model, args=args,
        train_dataset=datasets_dict["train"],
        eval_dataset=datasets_dict["val"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2), freeze_cb],
    )

    trainer.train()

    epoch_data = []
    for entry in trainer.state.log_history:
        if "eval_loss" in entry:
            epoch_data.append({
                "epoch": entry.get("epoch", 0),
                "val_loss": entry["eval_loss"],
                "val_f1_ai": entry.get("eval_f1_ai", 0),
            })

    preds = trainer.predict(datasets_dict["test"])
    logits_test = preds.predictions
    y_proba = torch.softmax(torch.tensor(logits_test), dim=-1).numpy()
    y_pred = np.argmax(logits_test, axis=-1)
    y_true = test_df["label_int"].values

    test_acc = accuracy_score(y_true, y_pred)
    test_f1_ai = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    test_f1_human = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    test_precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    test_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    test_auc = roc_auc_score(y_true, y_proba[:, 1]) if len(np.unique(y_true)) > 1 else 0

    print(f"\n  TEST RESULTS:")
    print(f"    Accuracy:     {test_acc*100:.2f}%")
    print(f"    F1 (AI):      {test_f1_ai*100:.2f}%")
    print(f"    F1 (Human):   {test_f1_human*100:.2f}%")
    print(f"    Precision:    {test_precision*100:.2f}%")
    print(f"    Recall:       {test_recall*100:.2f}%")
    print(f"    AUC-ROC:      {test_auc:.4f}")
    print(f"    Trainable:    {trainable_params:,} / {total_params:,} ({trainable_pct}%)")

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_key,
        "dataset": dataset_key,
        "config": lora_cfg["name"],
        "seed": seed,
        "lora_r": lora_cfg["r"],
        "lora_alpha": lora_cfg["lora_alpha"],
        "lora_dropout": lora_cfg["lora_dropout"],
        "lr": lora_cfg["lr"],
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "test_accuracy": round(test_acc, 4),
        "test_f1_ai": round(test_f1_ai, 4),
        "test_f1_human": round(test_f1_human, 4),
        "test_precision_ai": round(test_precision, 4),
        "test_recall_ai": round(test_recall, 4),
        "test_auc_roc": round(test_auc, 4),
        "n_epochs": len(epoch_data),
        "best_val_f1": max(e["val_f1_ai"] for e in epoch_data) if epoch_data else 0,
        "final_val_loss": epoch_data[-1]["val_loss"] if epoch_data else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning Experiments")
    parser.add_argument("--model", type=str, default="arabert")
    parser.add_argument("--temps", type=str, default=None)
    args = parser.parse_args()

    temps = args.temps.split(",") if args.temps else TEMP_KEYS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    state = SafeState(f"lora_{args.model}")
    state.load()
    results = ExperimentResult(RESULTS_DIR / "lora_tuning_results.csv")

    for dataset_key in temps:
        dataset_path = DATA_DIR / DATASET_TEMPS[dataset_key]["file"]
        if not dataset_path.exists():
            print(f"[SKIP] Dataset not found: {dataset_path.name}")
            continue

        for lora_cfg in LORA_CONFIGS:
            for seed in SEEDS:
                item_id = f"{args.model}_{dataset_key}_{lora_cfg['name']}_seed{seed}"
                if state.is_done(item_id):
                    print(f"[SKIP] {item_id} already completed")
                    continue

                try:
                    result = run_lora_experiment(args.model, dataset_key, lora_cfg, device, seed)
                    results.append(**result)
                    results.save()
                    state.mark_completed(item_id)
                    state.save()
                except Exception as e:
                    import traceback
                    print(f"[ERROR] {item_id}: {e}")
                    print(traceback.format_exc()[-1500:])
                    log_experiment(f"lora_{args.model}", "run_failed", f"{item_id}: {e}")
                    continue

    results.save()
    print(f"\nDone! LoRA results saved to: {RESULTS_DIR / 'lora_tuning_results.csv'}")


if __name__ == "__main__":
    atomic_run(main, "experiment_lora")
