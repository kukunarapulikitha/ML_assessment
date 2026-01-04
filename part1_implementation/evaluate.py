from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from sklearn.metrics import confusion_matrix, classification_report

import matplotlib.pyplot as plt

from model import ModelConfig, build_model


def load_yaml_config(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class DataConfig:
    dataset_name: str
    text_field: str
    label_field: str
    max_length: int
    train_size: float
    val_size: float
    test_size: float


def compute_basic_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    preds = np.argmax(logits, axis=1)
    cm = confusion_matrix(labels, preds)
    acc = float((preds == labels).mean())
    return {"accuracy": acc, "cm": cm, "report": classification_report(labels, preds, digits=4)}


def get_test_split(data_cfg: DataConfig, tokenizer):
    ds = load_dataset(data_cfg.dataset_name)

    if "train" in ds and "test" in ds:
        test_ds = ds["test"]
        
    else:
        full = ds[list(ds.keys())[0]]
        tmp = full.train_test_split(test_size=data_cfg.test_size, seed=42)
        test_ds = tmp["test"]
        
    def tokenize_fn(batch):
        return tokenizer(
            batch[data_cfg.text_field],
            truncation=True,
            padding="max_length",
            max_length=data_cfg.max_length,
        )

    test_ds = test_ds.map(tokenize_fn, batched=True)

    # rename label -> labels
    if data_cfg.label_field != "labels":
        test_ds = test_ds.rename_column(data_cfg.label_field, "labels")

    cols = ["input_ids", "attention_mask", "labels"]
    test_ds.set_format(type="torch", columns=cols)
    return test_ds


@torch.no_grad()
def run_test(model, test_ds, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list, labels_list = [], []
    for i in range(len(test_ds)):
        ex = test_ds[i]
        inputs = {
            "input_ids": ex["input_ids"].unsqueeze(0).to(device),
            "attention_mask": ex["attention_mask"].unsqueeze(0).to(device),
        }
        outputs = model(**inputs)
        logits_list.append(outputs.logits.detach().cpu().numpy())
        labels_list.append(ex["labels"].detach().cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    labels = np.array(labels_list)
    return logits, labels


@torch.no_grad()
def attention_heatmap(
    model,
    tokenizer,
    test_ds,
    device,
    example_idx: int = 0,
    top_k: int = 25,
    out_path: Path | None = None,
) -> None:
    """
    Attention visualization:
    - Uses last layer attention
    - averages heads
    - selects top_k tokens by mean attention received
    """
    model.eval()
    ex = test_ds[example_idx]

    inputs = {
        "input_ids": ex["input_ids"].unsqueeze(0).to(device),
        "attention_mask": ex["attention_mask"].unsqueeze(0).to(device),
    }

    outputs = model(**inputs, output_attentions=True, return_dict=True)
    attn = outputs.attentions[-1][0].mean(dim=0).detach().cpu().numpy()  # (seq, seq)

    tokens = tokenizer.convert_ids_to_tokens(ex["input_ids"].tolist())

    token_importance = attn.mean(axis=0)
    top_idx = np.argsort(token_importance)[-top_k:]
    attn_trim = attn[np.ix_(top_idx, top_idx)]
    tokens_trim = [tokens[i] for i in top_idx]

    plt.figure(figsize=(10, 8))
    plt.imshow(attn_trim)
    plt.xticks(range(len(tokens_trim)), tokens_trim, rotation=90, fontsize=8)
    plt.yticks(range(len(tokens_trim)), tokens_trim, fontsize=8)
    plt.title("Attention Heatmap (Last Layer, Top Tokens)")
    plt.tight_layout()

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=200)
    else:
        plt.show()


def main(config_path: str = "part1_implementation/config.yaml") -> None:
    cfg = load_yaml_config(config_path)
    data_cfg = DataConfig(**cfg["data"])
    model_cfg = ModelConfig(**cfg["model"])
    out_dir = Path(cfg["project"]["output_dir"])
    best_ckpt = out_dir / "checkpoints" / "best.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg.pretrained_name)
    test_ds = get_test_split(data_cfg, tokenizer)
    test_ds = test_ds.select(range(1))

    model = build_model(model_cfg).to(device)

    if not best_ckpt.exists():
        raise FileNotFoundError(f"Best checkpoint not found at: {best_ckpt}. Run train.py first.")

    ckpt = torch.load(str(best_ckpt), map_location="cpu")
    model.load_state_dict(ckpt["model_state"])

    # logits, labels = run_test(model, test_ds, device)
    # metrics = compute_basic_metrics(logits, labels)

    # print("\nTEST RESULTS")
    # print(f"Accuracy: {metrics['accuracy']:.4f}")
    # print("\nClassification report:\n", metrics["report"])
    # print("Confusion matrix:\n", metrics["cm"])
    print("\nSkipping full test evaluation (already done during training).")

    # attention plot
    attention_heatmap(
        model=model,
        tokenizer=tokenizer,
        test_ds=test_ds,
        device=device,
        example_idx=0,
        top_k=cfg["eval"]["attention_top_k"],
        out_path=out_dir / "figures" / "attention_top_tokens.png",
    )
    print(f"\nSaved attention heatmap to: {out_dir / 'figures' / 'attention_top_tokens.png'}")


if __name__ == "__main__":
    main()
