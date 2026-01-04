from __future__ import annotations

import os
import time
from tqdm.auto import tqdm
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Any, List, Optional


import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from datasets import load_dataset

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

from model import ModelConfig, build_model, count_trainable_parameters


# ----------------------------
# Reproducibility
# ----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------
# Metrics
# ----------------------------
def compute_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


# ----------------------------
# Configs
# ----------------------------
@dataclass
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    warmup_ratio: float
    max_grad_norm: float
    patience: int
    label_smoothing: float

    # added (optional)
    freeze_encoder: bool = False  # freeze pretrained encoder/base model


@dataclass
class DataConfig:
    dataset_name: str
    text_field: str
    label_field: str
    max_length: int
    train_size: float
    val_size: float
    test_size: float


@dataclass
class ProjectConfig:
    name: str
    output_dir: str
    seed: int


@dataclass
class LoggingConfig:
    use_tensorboard: bool
    log_every_steps: int


@dataclass
class EvalConfig:
    # added (optional)
    do_test: bool = True
    do_attention_viz: bool = True
    attention_num_samples: int = 1         # how many examples to visualize
    attention_layer: int = -1              # which layer (-1 = last)
    attention_top_k: int = 25              # trim heatmap to top-k tokens
    save_plots: bool = True                # save confusion + attention plots


# ----------------------------
# YAML loading
# ----------------------------
def load_yaml_config(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ----------------------------
# Data
# ----------------------------
def build_dataloaders(
    data_cfg: DataConfig,
    tokenizer,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Loads dataset + creates train/val/test splits and PyTorch DataLoaders.
    Ensures label key is named 'labels' (HF convention).
    """
    ds = load_dataset(data_cfg.dataset_name)

    # imdb is already train/test; create val from train
    if "train" in ds and "test" in ds:
        train_full = ds["train"]
        test_ds = ds["test"]

        split = train_full.train_test_split(test_size=data_cfg.val_size, seed=42)
        train_ds = split["train"]
        val_ds = split["test"]
    else:
        # generic fallback: single split -> create train/val/test
        full = ds[list(ds.keys())[0]]
        tmp = full.train_test_split(test_size=(data_cfg.val_size + data_cfg.test_size), seed=42)
        train_ds = tmp["train"]
        rest = tmp["test"].train_test_split(
            test_size=data_cfg.test_size / (data_cfg.val_size + data_cfg.test_size),
            seed=42,
        )
        val_ds = rest["train"]
        test_ds = rest["test"]

    def tokenize_fn(batch: Dict[str, List[Any]]) -> Dict[str, Any]:
        return tokenizer(
            batch[data_cfg.text_field],
            truncation=True,
            padding="max_length",
            max_length=data_cfg.max_length,
        )

    train_ds = train_ds.map(tokenize_fn, batched=True)
    val_ds = val_ds.map(tokenize_fn, batched=True)
    test_ds = test_ds.map(tokenize_fn, batched=True)

    # IMPORTANT: rename to 'labels' so batches have batch["labels"]
    if data_cfg.label_field != "labels":
        train_ds = train_ds.rename_column(data_cfg.label_field, "labels")
        val_ds = val_ds.rename_column(data_cfg.label_field, "labels")
        test_ds = test_ds.rename_column(data_cfg.label_field, "labels")

    cols = ["input_ids", "attention_mask", "labels"]
    train_ds.set_format(type="torch", columns=cols)
    val_ds.set_format(type="torch", columns=cols)
    test_ds.set_format(type="torch", columns=cols)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


# ----------------------------
# Freeze encoder (base model)
# ----------------------------
def freeze_encoder(model: torch.nn.Module) -> None:
    """
    Tries to freeze the underlying transformer encoder/backbone.
    Works for many HF models and common wrappers.
    """
    # Prefer HF convention: model.base_model (some custom wrappers expose this)
    if hasattr(model, "base_model") and isinstance(getattr(model, "base_model"), torch.nn.Module):
        for p in model.base_model.parameters():
            p.requires_grad = False
        return

    # Try common backbone attribute names
    for attr in ("distilbert", "bert", "roberta", "albert", "deberta", "electra", "xlnet"):
        if hasattr(model, attr) and isinstance(getattr(model, attr), torch.nn.Module):
            for p in getattr(model, attr).parameters():
                p.requires_grad = False
            return

    # Fall back: freeze everything except classifier-like heads
    head_keywords = ("classifier", "score", "head", "fc", "pre_classifier")
    for name, p in model.named_parameters():
        if any(k in name.lower() for k in head_keywords):
            p.requires_grad = True
        else:
            p.requires_grad = False


# ----------------------------
# Checkpointing
# ----------------------------
def save_checkpoint(path: Path, model: torch.nn.Module, optimizer, scheduler, epoch: int, best_f1: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optim_state": optimizer.state_dict(),
            "sched_state": scheduler.state_dict(),
            "best_f1": best_f1,
        },
        str(path),
    )


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer=None, scheduler=None) -> Tuple[int, float]:
    ckpt = torch.load(str(path), map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optim_state" in ckpt:
        optimizer.load_state_dict(ckpt["optim_state"])
    if scheduler is not None and "sched_state" in ckpt:
        scheduler.load_state_dict(ckpt["sched_state"])
    return int(ckpt.get("epoch", 0)), float(ckpt.get("best_f1", 0.0))


# ----------------------------
# Evaluation helpers
# ----------------------------
@torch.no_grad()
def predict_logits(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for batch in tqdm(loader, desc="Evaluating", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        all_logits.append(outputs.logits.detach().cpu().numpy())
        all_labels.append(batch["labels"].detach().cpu().numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Optional[Path] = None,
    title: str = "Confusion Matrix",
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


@torch.no_grad()
def attention_viz_one_sample(
    model: torch.nn.Module,
    tokenizer,
    dataset,  # HF dataset with torch format
    device: torch.device,
    layer: int = -1,
    top_k: int = 25,
    out_path: Optional[Path] = None,
) -> None:
    """
    Creates an attention heatmap (trimmed to top-k tokens) for one dataset example.
    Uses mean over heads, then token importance = mean(attn over rows).
    """
    if len(dataset) == 0:
        return

    sample = dataset[0]
    inputs = {
        "input_ids": sample["input_ids"].unsqueeze(0).to(device),
        "attention_mask": sample["attention_mask"].unsqueeze(0).to(device),
    }

    outputs = model(**inputs, output_attentions=True, return_dict=True)
    # attentions: tuple(num_layers) of (batch, heads, seq, seq)
    attn = outputs.attentions[layer][0].mean(dim=0).detach().cpu().numpy()  # (seq, seq)

    tokens = tokenizer.convert_ids_to_tokens(sample["input_ids"].tolist())
    token_importance = attn.mean(axis=0)  # (seq,)
    top_idx = np.argsort(token_importance)[-top_k:]
    attn_trim = attn[np.ix_(top_idx, top_idx)]
    tokens_trim = [tokens[i] for i in top_idx]

    plt.figure(figsize=(10, 8))
    sns.heatmap(attn_trim, xticklabels=tokens_trim, yticklabels=tokens_trim, cmap="viridis")
    plt.title(f"Attention Heatmap (Layer {layer}, Top {top_k} tokens)")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=200)
    plt.show()
    plt.close()


# ----------------------------
# Main
# ----------------------------
def main(config_path: str = "part1_implementation/config.yaml") -> None:
    cfg = load_yaml_config(config_path)

    project = ProjectConfig(**cfg["project"])
    data_cfg = DataConfig(**cfg["data"])
    train_cfg = TrainConfig(**cfg["train"])
    model_cfg = ModelConfig(**cfg["model"])
    log_cfg = LoggingConfig(**cfg["logging"])
    eval_cfg = EvalConfig(**cfg.get("eval", {}))  # optional section

    set_seed(project.seed)

    out_dir = Path(project.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.pretrained_name)
    train_loader, val_loader, test_loader = build_dataloaders(data_cfg, tokenizer, train_cfg.batch_size)

    model = build_model(model_cfg).to(device)

    # optional: freeze encoder/backbone
    if train_cfg.freeze_encoder:
        freeze_encoder(model)

    print(f"Trainable parameters: {count_trainable_parameters(model):,}")

    # regularization option: label smoothing (set >0 in config to use)
    if train_cfg.label_smoothing > 0.0:
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=train_cfg.label_smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

    total_steps = len(train_loader) * train_cfg.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(train_cfg.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    writer = None
    if log_cfg.use_tensorboard:
        writer = SummaryWriter(log_dir=str(out_dir / "runs"))

    best_val_f1 = 0.0
    patience_counter = 0

    ckpt_path = out_dir / "checkpoints" / "last.pt"
    best_path = out_dir / "checkpoints" / "best.pt"

    start_epoch = 0
    if ckpt_path.exists():
        start_epoch, best_val_f1 = load_checkpoint(ckpt_path, model, optimizer, scheduler)
        start_epoch += 1
        print(f"Resumed from {ckpt_path} at epoch={start_epoch}, best_f1={best_val_f1:.4f}")

    global_step = 0
    for epoch in range(start_epoch, train_cfg.epochs):
        print(f"\nEpoch {epoch+1}/{train_cfg.epochs}")
        t0 = time.time()

    # -------- TRAIN --------
    model.train()
    train_loss = 0.0

    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()

        outputs = model(**batch)  # batch includes labels
        loss = criterion(outputs.logits, batch["labels"])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.max_grad_norm)
        optimizer.step()
        scheduler.step()

        train_loss += loss.item()
        global_step += 1

        if writer and (global_step % log_cfg.log_every_steps == 0):
            writer.add_scalar("train/loss_step", loss.item(), global_step)


        avg_train_loss = train_loss / max(1, len(train_loader))
        print(f"Train Loss: {avg_train_loss:.4f}")

        

        # -------- VALIDATION --------
        val_logits, val_labels = predict_logits(model, val_loader, device)
        metrics = compute_metrics(val_logits, val_labels)

        elapsed = time.time() - t0
        print(f"Val F1: {metrics['f1']:.4f} | Val Acc: {metrics['accuracy']:.4f} | Time: {elapsed:.1f}s")

        if writer:
            writer.add_scalar("train/loss_epoch", avg_train_loss, epoch)
            writer.add_scalar("val/f1", metrics["f1"], epoch)
            writer.add_scalar("val/accuracy", metrics["accuracy"], epoch)
            writer.add_scalar("timing/epoch_seconds", elapsed, epoch)

        # -------- CHECKPOINTS --------
        save_checkpoint(ckpt_path, model, optimizer, scheduler, epoch, best_val_f1)

        # -------- EARLY STOPPING --------
        if metrics["f1"] > best_val_f1:
            best_val_f1 = metrics["f1"]
            patience_counter = 0
            save_checkpoint(best_path, model, optimizer, scheduler, epoch, best_val_f1)
            print("✅ Saved best checkpoint")
        else:
            patience_counter += 1
            if patience_counter >= train_cfg.patience:
                print("⛔ Early stopping triggered")
                break

    if writer:
        writer.close()

    print(f"\nDone. Best Val F1: {best_val_f1:.4f}")
    print(f"Best checkpoint: {best_path}")

    # ----------------------------
    # TEST + CONFUSION MATRIX
    # ----------------------------
    if eval_cfg.do_test:
        if best_path.exists():
            load_checkpoint(best_path, model, optimizer=None, scheduler=None)
            print("Loaded best checkpoint for testing.")
        else:
            print("Best checkpoint not found; using current model weights for testing.")

        test_logits, test_labels = predict_logits(model, test_loader, device)
        test_metrics = compute_metrics(test_logits, test_labels)

        print(
            "\n"
            f"Test Accuracy:  {test_metrics['accuracy']:.4f}\n"
            f"Test Precision: {test_metrics['precision']:.4f}\n"
            f"Test Recall:    {test_metrics['recall']:.4f}\n"
            f"Test F1:        {test_metrics['f1']:.4f}\n"
        )

        y_pred = np.argmax(test_logits, axis=1)
        cm_path = (out_dir / "plots" / "confusion_matrix.png") if eval_cfg.save_plots else None
        plot_confusion_matrix(test_labels, y_pred, out_path=cm_path, title="Confusion Matrix (Test)")

    # ----------------------------
    # ATTENTION VISUALIZATION
    # ----------------------------
    if eval_cfg.do_attention_viz:
        # Rebuild tokenized HF datasets (so we can index a sample easily)
        ds = load_dataset(data_cfg.dataset_name)
        if "train" in ds and "test" in ds:
            train_full = ds["train"]
            split = train_full.train_test_split(test_size=data_cfg.val_size, seed=42)
            test_ds = ds["test"]
        else:
            full = ds[list(ds.keys())[0]]
            tmp = full.train_test_split(test_size=(data_cfg.val_size + data_cfg.test_size), seed=42)
            rest = tmp["test"].train_test_split(
                test_size=data_cfg.test_size / (data_cfg.val_size + data_cfg.test_size),
                seed=42,
            )
            test_ds = rest["test"]

        def tokenize_fn(batch: Dict[str, List[Any]]) -> Dict[str, Any]:
            return tokenizer(
                batch[data_cfg.text_field],
                truncation=True,
                padding="max_length",
                max_length=data_cfg.max_length,
            )

        test_ds = test_ds.map(tokenize_fn, batched=True)
        if data_cfg.label_field != "labels":
            test_ds = test_ds.rename_column(data_cfg.label_field, "labels")
        test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

        if best_path.exists():
            load_checkpoint(best_path, model, optimizer=None, scheduler=None)

        model.eval()

        for i in range(min(eval_cfg.attention_num_samples, len(test_ds))):
            # move sample i to front by simple slice-ish approach
            sample_ds = test_ds.select([i])

            attn_path = None
            if eval_cfg.save_plots:
                attn_path = out_dir / "plots" / f"attention_heatmap_sample{i}.png"

            attention_viz_one_sample(
                model=model,
                tokenizer=tokenizer,
                dataset=sample_ds,
                device=device,
                layer=eval_cfg.attention_layer,
                top_k=eval_cfg.attention_top_k,
                out_path=attn_path,
            )

        if eval_cfg.save_plots:
            print(f"Saved plots to: {out_dir / 'plots'}")


if __name__ == "__main__":
    main()
  