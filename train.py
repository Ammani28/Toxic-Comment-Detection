import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

def main():
    print("🚀 rakshaka AI - Model training is started...")

    
    dataset_file = "toxic_telugu_english_dataset.csv" 
    
    if not os.path.exists(dataset_file):
        print(f"❌ Error: File {dataset_file} not found in the folder! Please check the file name.")
        return

    
    if dataset_file.endswith('.csv'):
        df = pd.read_csv(dataset_file)
    else:
        df = pd.read_excel(dataset_file)

    
    df = df.rename(columns={df.columns[0]: 'text', df.columns[1]: 'label'})
    
    
    df['label'] = df['label'].astype(int)

    
    dataset = Dataset.from_pandas(df)
    dataset = dataset.train_test_split(test_size=0.1) 

    
    MODEL_NAME = "xlm-roberta-base"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=64)

    print("🔄 Convert text into tokens(AI is Understanding)...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    
    
    id2label = {0: "TOXIC", 1: "CLEAN"}
    label2id = {"TOXIC": 0, "CLEAN": 1}

    
    model = AutoModelForSequenceClassification.from_pretrained(
        "xlm-roberta-base", 
        num_labels=2,
        id2label=id2label,
        label2id=label2id
    )

    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"💻 Here Model [{device.upper()}] is Running.")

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

    
    print("🔥 Started Training... Wait for sometime (Pattern Learning)...")
    trainer.train()

    
    output_dir = "./rakshaka_ai_model"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"🎉 success! Model is running in file '{output_dir}' Folders saved!")

if __name__ == "__main__":
    main()