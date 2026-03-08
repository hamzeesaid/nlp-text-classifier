"""Fine-tune a transformer for text classification."""
import argparse
import yaml
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(args):
    cfg = load_config(args.config)
    if args.data:
        cfg["data"]["train_file"] = args.data

    labels = cfg["labels"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for i, l in enumerate(labels)}

    df = pd.read_csv(cfg["data"]["train_file"])
    df["label_id"] = df[cfg["data"]["label_column"]].map(label2id)
    df = df.dropna(subset=["label_id"])

    train_df, val_df = train_test_split(df, test_size=cfg["data"]["test_size"], stratify=df["label_id"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])

    def tokenize(batch):
        return tokenizer(batch[cfg["data"]["text_column"]], truncation=True, max_length=cfg["model"]["max_length"])

    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "labels"})).map(tokenize, batched=True)
    val_ds = Dataset.from_pandas(val_df[["text", "label_id"]].rename(columns={"label_id": "labels"})).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["name"],
        num_labels=cfg["model"]["num_labels"],
        id2label=id2label,
        label2id=label2id,
    )

    training_args = TrainingArguments(
        output_dir=cfg["training"]["output_dir"],
        num_train_epochs=cfg["training"]["epochs"],
        per_device_train_batch_size=cfg["training"]["batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        evaluation_strategy="steps",
        eval_steps=cfg["training"]["eval_steps"],
        save_steps=cfg["training"]["save_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="wandb" if cfg.get("wandb", {}).get("enabled") else "none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(cfg["training"]["output_dir"])
    tokenizer.save_pretrained(cfg["training"]["output_dir"])
    print(f"Model saved to {cfg['training']['output_dir']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data", default=None)
    main(parser.parse_args())
