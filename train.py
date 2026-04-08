import pandas as pd
import numpy as np
import torch
import os
import warnings

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from utils import NewsDataset

warnings.filterwarnings("ignore")

# -----------------------------
# CONSTANTS
# -----------------------------
SEED = 42
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "model/checkpoint-250"
MAX_LEN = 192
SAMPLE_PER_CLASS = 2500


# -----------------------------
# SET RANDOM SEED
# -----------------------------
def set_seed(seed=SEED):

    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# LOAD DATASET
# -----------------------------
def load_data():

    try:

        fake_df = pd.read_csv("data/fake.csv")
        real_df = pd.read_csv("data/real.csv")

        fake_df["label"] = 1
        real_df["label"] = 0

        fake_df["content"] = fake_df["title"].astype(str) + " " + fake_df["text"].astype(str)
        real_df["content"] = real_df["title"].astype(str) + " " + real_df["text"].astype(str)

        # balance dataset
        fake_df = fake_df.sample(min(SAMPLE_PER_CLASS, len(fake_df)), random_state=SEED)
        real_df = real_df.sample(min(SAMPLE_PER_CLASS, len(real_df)), random_state=SEED)

        df = pd.concat([fake_df, real_df], ignore_index=True)

        df = df[["content", "label"]]

        df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

        return df

    except Exception as e:

        raise FileNotFoundError(
            f"Dataset loading error: {e}. Make sure data/fake.csv and data/real.csv exist."
        )


# -----------------------------
# TRAIN MODEL
# -----------------------------
def train_model():

    print("🚀 Starting training...")

    set_seed()

    df = load_data()

    print("Dataset size:", len(df))
    print("Class distribution:")
    print(df["label"].value_counts())

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df["content"].tolist(),
        df["label"].tolist(),
        test_size=0.2,
        random_state=SEED,
        stratify=df["label"].tolist(),
    )

    print("Loading tokenizer...")

    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    print("Tokenizing data...")

    train_encodings = tokenizer(
        train_texts,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
    )

    val_encodings = tokenizer(
        val_texts,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
    )

    train_dataset = NewsDataset(train_encodings, train_labels)
    val_dataset = NewsDataset(val_encodings, val_labels)

    print("Loading model...")

    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "REAL", 1: "FAKE"},
        label2id={"REAL": 0, "FAKE": 1},
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=1,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=1,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    # -----------------------------
    # METRICS
    # -----------------------------
    def compute_metrics(pred):

        labels = pred.label_ids

        preds = pred.predictions.argmax(-1)

        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary"
        )

        acc = accuracy_score(labels, preds)

        return {
            "accuracy": acc,
            "f1": f1,
            "precision": precision,
            "recall": recall,
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("Training model...")

    trainer.train()

    print("Evaluating model...")

    eval_results = trainer.evaluate()

    print("Validation Results:", eval_results)

    print("Saving model...")

    trainer.save_model(OUTPUT_DIR)

    tokenizer.save_pretrained(OUTPUT_DIR)

    print("✅ Model saved to", OUTPUT_DIR)

    return model, tokenizer


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_model()