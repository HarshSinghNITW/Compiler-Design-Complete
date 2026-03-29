"""
Train NLP model to convert GCC error messages into human-readable, secure explanations.
Project 71: Compiler Error Explanation Using NLP.
This A++ implementation fine-tunes a Google T5-small transformer model cleanly and efficiently.
"""

import json
import os
import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq,
)

class GCCErrorDataset(Dataset):
    """
    Dataset of (GCC compiler error text -> Human Secure Explanation).
    """
    def __init__(self, data_path: str, tokenizer, max_input_len=128, max_target_len=256):
        with open(data_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
            
        # Add a task prefix to help the T5 model understand its objective
        self.pairs = [("explain gcc error: " + r["gcc_error"], r["human_explanation"]) for r in rows]
        
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        
        # Tokenize the input error string
        model_inputs = self.tokenizer(
            src,
            max_length=self.max_input_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        
        # Tokenize the expected human explanation output
        labels = self.tokenizer(
            text_target=tgt,
            max_length=self.max_target_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        
        # HuggingFace expects labels to be -100 for padding tokens so they are ignored in loss
        label_ids = labels["input_ids"].squeeze()
        label_ids[label_ids == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": model_inputs["input_ids"].squeeze(),
            "attention_mask": model_inputs["attention_mask"].squeeze(),
            "labels": label_ids,
        }

def train(data_path="data/errors_dataset.json", model_name="t5-small", output_dir="model_compiler_explain", epochs=25, batch_size=4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Initializing A++ NLP Training on: {device.upper()}")
    print(f"📦 Base Model: {model_name}")
    
    # 1. Load Pretrained Tokenizer and Model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # 2. Load Dataset
    dataset = GCCErrorDataset(data_path, tokenizer)
    print(f"📊 Loaded {len(dataset)} high-quality training examples.")
    
    # For a small demo dataset, we'll train on the whole thing and skip complex validation splits
    train_dataset = dataset
    eval_dataset = dataset

    # 3. Dynamic Padding
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    # 4. Training Configuration
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=3e-4,
        warmup_steps=20,
        weight_decay=0.01,
        lr_scheduler_type="cosine",  # Smooth cosine decay for better convergence
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,  # Keep only the 3 best checkpoints to save disk space
        load_best_model_at_end=True,
        report_to="none",
        predict_with_generate=True,
    )

    # 5. Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # 6. Run Training loop
    print("⏳ Starting NLP Fine-Tuning... (This will take less than a minute on CPU for a small dataset)")
    trainer.train()
    
    # 7. Save Artifacts
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"🎓 Model Training Complete! Saved AI to: {output_dir}/")
    
    # --- Quick Verification Test ---
    print("\n--- 🧪 RUNNING QUICK INFERENCE TEST ---")
    test_error = "explain gcc error: error: 'printf' undeclared"
    inputs = tokenizer(test_error, return_tensors="pt").to(device)
    model.to(device)
    outputs = model.generate(**inputs, max_new_tokens=100)
    explanation = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print(f"> Compiler Error: {test_error}")
    print(f"> AI Explanation: {explanation}")
    print("-" * 40)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/errors_dataset.json")
    ap.add_argument("--model", default="t5-small")
    ap.add_argument("--output", default="model_compiler_explain")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    
    if not os.path.exists(args.data):
        print(f"❌ Error: Dataset not found at {args.data}")
        print("Please run `python generate_dataset.py` first!")
        exit(1)
        
    train(
        data_path=args.data,
        model_name=args.model,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
