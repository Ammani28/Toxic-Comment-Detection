import os
import glob
import pandas as pd
import random

OUTPUT_FILE = "final_master_dataset.csv"

# Context Emojis for Augmentation
TOXIC_EMOJIS = ["🤡", "🤮", "💩", "🖕", "🤬", "🗑️", "🐍", "🤦‍♂️", "👎"]
SAFE_EMOJIS = ["❤️", "🔥", "👏", "👍", "💯", "😍", "😊", "🎉", "🙌"]

# 1. Folder lo unna anni CSV files ni scan cheyyi
csv_files = glob.glob("*.csv")
# Filter out target file if it already exists
csv_files = [f for f in csv_files if f != OUTPUT_FILE]

print(f"🔍 Found {len(csv_files)} CSV files in folder: {csv_files}")

dfs = []
for file in csv_files:
    try:
        df = pd.read_csv(file)
        # Find text and label columns dynamically
        text_col = 'text' if 'text' in df.columns else df.columns[0]
        label_col = 'label' if 'label' in df.columns else df.columns[1]
        
        df = df[[text_col, label_col]]
        df.columns = ['text', 'label']
        
        # Clean label values to binary (0 or 1)
        df['label'] = pd.to_numeric(df['label'], errors='coerce')
        df = df.dropna(subset=['label', 'text'])
        df['label'] = df['label'].astype(int)
        
        dfs.append(df)
        print(f"✅ Read {len(df)} rows from '{file}'")
    except Exception as e:
        print(f"⚠️ Could not read {file}: {e}")

if not dfs:
    print("❌ No CSV files found!")
    exit()

# 2. Combine all CSV data & Remove Duplicates
combined_df = pd.concat(dfs, ignore_index=True)
initial_rows = len(combined_df)

# Text row exact match duplicates cleanup
combined_df = combined_df.drop_duplicates(subset=['text']).reset_index(drop=True)
dedup_rows = len(combined_df)

print(f"\n📊 Total Collected Rows: {initial_rows}")
print(f"✨ Deduplicated Unique Rows: {dedup_rows}")

# 3. Apply Multi-Position Emoji Augmentation for High Accuracy
final_rows = []
for idx, row in combined_df.iterrows():
    text_val = str(row['text']).strip()
    lbl = int(row['label'])
    emojis = TOXIC_EMOJIS if lbl == 1 else SAFE_EMOJIS
    
    # Original Text
    final_rows.append({'text': text_val, 'label': lbl})
    
    # Augmented Emoji Text
    final_rows.append({'text': f"{text_val} {random.choice(emojis)}", 'label': lbl})

master_df = pd.DataFrame(final_rows)
# Remove any accidental duplicate created
master_df = master_df.drop_duplicates(subset=['text']).reset_index(drop=True)
# Shuffle rows
master_df = master_df.sample(frac=1).reset_index(drop=True)

# 4. Save Final Master Dataset
master_df.to_csv(OUTPUT_FILE, index=False)

print(f"\n🎉 SUCCESS! Created single unified file: '{OUTPUT_FILE}' with {len(master_df)} rows!")