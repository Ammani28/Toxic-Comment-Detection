import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

def main():
    print("🚀 Rakshaka AI - Model Training Started...")

    # 1. Target Master Dataset Name
    dataset_file = "final_master_dataset.csv" 
    
    if not os.path.exists(dataset_file):
        print(f"❌ Error: File {dataset_file} not found in the folder! Please run merge_all_datasets.py first.")
        return

    # 2. Dynamic File Reader
    print(f"📂 Loading dataset: {dataset_file}...")
    if dataset_file.endswith('.csv'):
        df = pd.read_csv(dataset_file)
    else:
        df = pd.read_excel(dataset_file)

    # 3. Standardize Columns (Handles any dynamic header)
    text_col = 'text' if 'text' in df.columns else df.columns[0]
    label_col = 'label' if 'label' in df.columns else df.columns[1]

    df = df[[text_col, label_col]]
    df.columns = ['text', 'label']
    df['label'] = df['label'].astype(int)

    print(f"✅ Loaded Dataset: {dataset_file} | Total Rows: {len(df)}")

    # 4. Convert to HuggingFace Dataset Format
    dataset = Dataset.from_pandas(df)
    dataset = dataset.train_test_split(test_size=0.1) 

    MODEL_NAME = "xlm-roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=64)

    print("🔄 Tokenizing text patterns for XLM-RoBERTa...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    # 5. Label Mappings (Standard Binary Setup)
    id2label = {0: "CLEAN", 1: "TOXIC"}
    label2id = {"CLEAN": 0, "TOXIC": 1}

    # 6. Load Pre-trained XLM-RoBERTa
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=2,
        id2label=id2label,
        label2id=label2id
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"💻 Running training on device: [{device.upper()}]")

    # 7. Training Arguments
    training_args = TrainingArguments(
        output_dir="./results",
        eval_strategy="epoch",      
        save_strategy="epoch",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=10,
        load_best_model_at_end=True
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
    )

    # 8. Start Fine-Tuning
    print("🔥 Fine-tuning XLM-RoBERTa on Master Teluglish Dataset...")
    trainer.train()

    # 9. Save Artifacts
    output_dir = "./rakshaka_ai_model"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"🎉 SUCCESS! Trained model weights saved to '{output_dir}' directory!")

if __name__ == "__main__":
    main()