import pandas as pd
import random

# Load original dataset if exists
try:
    df_orig = pd.read_csv(r"C:\Users\kotip\OneDrive\Documents\toxic\toxic_telugu_english_dataset.csv")
    df_orig['text'] = df_orig['text'].astype(str).str.strip()
except Exception:
    df_orig = pd.DataFrame(columns=['text', 'label'])

# --- DYNAMIC VOCABULARY FOR NATURAL CODE-MIXED TEXT ---

subjects = ["Orey", "Rey", "Arey", "Thu", "Bro", "Anna", "Abba", "Oi", ""]
toxic_nouns = [
    "vedhava", "wedhava", "vdhva", "lanja", "lamja", "boku", "bokuda", "bokugada",
    "puku", "pukulo", "pukoda", "modda", "moddalo", "mda", "dengey", "dengali",
    "pichoda", "pichidi", "wasteguda", "waste fellow", "lanjodaka", "lanjakodaka",
    "sodhi gadu", "solu gadu", "mga", "dba"
]

toxic_verbs_phrases = [
    "vachesadu ra cutting ivvadaniki", "vaguthunnav entra", "aapeyi nee sodhi",
    "scene ledhu dengey", "thu nee janma", "dhentha waste content ra",
    "pure waste fellow vi nuvvu", "dheniki ra neeku ee overaction",
    "kochem aina puku lo paityam thagginchuko", "pichi vaagudu vaagaku",
    "solu aapi mookatame", "pithav le kani po", "thupuk nee moham meeda"
]

positive_phrases = [
    "chala bagundi bro video", "really helpful content anna", "super presentation",
    "keep rocking team", "excellent explanation bro", "awesome content",
    "bro info chala baaga cheppavu", "good job done by team", "inspiring video",
    "perfect ga cheppavu bro", "simply superb analysis", "great work keep it up",
    "next video eppudu bro", "love from ap ts bro", "informative content bro"
]

fillers = ["ra", "bro", "anna", "boss", "dude", "mowa", "ga", ""]
emojis_pos = ["🔥", "👍", "👏", "❤️", "🙌", "💯", "✨", ""]
emojis_neg = ["👎", "🤮", "🤡", "💩", "🤬", "😡", ""]

generated_data = []

# Generate Dynamic Toxic Data (Label 1) - 750 samples
for _ in range(750):
    subj = random.choice(subjects)
    noun = random.choice(toxic_nouns)
    verb = random.choice(toxic_verbs_phrases)
    filler = random.choice(fillers)
    emoji = random.choice(emojis_neg)
    
    # Mix sentence structures randomly
    pattern = random.choice([1, 2, 3, 4])
    if pattern == 1:
        text = f"{subj} {noun} {verb} {filler} {emoji}"
    elif pattern == 2:
        text = f"{subj} {verb} {noun} {emoji}"
    elif pattern == 3:
        text = f"{noun} {filler}, {verb} {emoji}"
    else:
        text = f"{verb} {noun} {filler} {emoji}"
        
    # Clean whitespace
    clean_text = " ".join(text.split())
    generated_data.append({"text": clean_text, "label": 1})

# Generate Dynamic Non-Toxic Data (Label 0) - 750 samples
for _ in range(750):
    phrase = random.choice(positive_phrases)
    filler = random.choice(fillers)
    emoji = random.choice(emojis_pos)
    
    pattern = random.choice([1, 2])
    if pattern == 1:
        text = f"{phrase} {filler} {emoji}"
    else:
        text = f"{phrase} {emoji}"
        
    clean_text = " ".join(text.split())
    generated_data.append({"text": clean_text, "label": 0})

# Merge with Original & Drop Duplicates
df_combined = pd.concat([df_orig, pd.DataFrame(generated_data)], ignore_index=True)
df_combined['text'] = df_combined['text'].astype(str).str.strip()
df_combined = df_combined.drop_duplicates(subset=['text']).reset_index(drop=True)

# Save to CSV
output_file = r"C:\Users\kotip\OneDrive\Documents\toxic\toxic_telugu_english_scaled_1k.csv"
df_combined.to_csv(output_file, index=False)

print(f"✅ Advanced Dataset Created Successfully!")
print(f"Total Unique Samples: {len(df_combined)}")
print("\nClass Counts:\n", df_combined['label'].value_counts())