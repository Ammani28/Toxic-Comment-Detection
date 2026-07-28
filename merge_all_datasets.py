import os
import pandas as pd
import random

FILES_TO_MERGE = [
    "toxic_telugu_english_dataset.csv",
    "toxic_telugu_english_real_benchmark.csv",
    "toxic_telugu_english_scaled_1k.csv"
]

OUTPUT_FILE = "master_toxic_dataset_6k.csv"

# Context-Aware Emoji Sets
TOXIC_EMOJIS = ["🤡", "🤮", "💩", "🖕", "🤬", "🗑️", "🐍", "🤦‍♂️", "👎"]
SAFE_EMOJIS = ["❤️", "🔥", "👏", "👍", "💯", "😍", "😊", "🎉", "🙌"]

dfs = []
for file in FILES_TO_MERGE:
    if os.path.exists(file):
        temp_df = pd.read_csv(file)
        text_col = 'text' if 'text' in temp_df.columns else temp_df.columns[0]
        label_col = 'label' if 'label' in temp_df.columns else temp_df.columns[1]
        temp_df = temp_df[[text_col, label_col]]
        temp_df.columns = ['text', 'label']
        dfs.append(temp_df)

combined_df = pd.concat(dfs, ignore_index=True)
combined_df = combined_df.drop_duplicates(subset=['text']).reset_index(drop=True)

augmented_rows = []

for index, row in combined_df.iterrows():
    orig_text = str(row['text']).strip()
    lbl = int(row['label'])
    
    emojis = TOXIC_EMOJIS if lbl == 1 else SAFE_EMOJIS
    
    # 1. Plain Original
    augmented_rows.append({'text': orig_text, 'label': lbl})
    
    # 2. Emoji at End
    augmented_rows.append({'text': f"{orig_text} {random.choice(emojis)}", 'label': lbl})
    
    # 3. Emoji at Start
    augmented_rows.append({'text': f"{random.choice(emojis)} {orig_text}", 'label': lbl})
    
    # 4. Emoji at Both Ends (Sarcastic intensity)
    augmented_rows.append({'text': f"{random.choice(emojis)} {orig_text} {random.choice(emojis)}", 'label': lbl})

master_df = pd.DataFrame(augmented_rows)
master_df = master_df.drop_duplicates(subset=['text']).reset_index(drop=True)
master_df = master_df.sample(frac=1).reset_index(drop=True)

master_df.to_csv(OUTPUT_FILE, index=False)
print(f"🚀 SUCCESS! Research Dataset Created with TOTAL {len(master_df)} ROWS!")