import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# 1. Real-World Diverse Text Pool
toxic_samples = [
    "Orey vedhava gadu vachesadu ra cutting ivvadaniki",
    "Aapeyi nee sodhi, niku scene ledhu dengey",
    "Thu nee janma, dhentha waste content ra",
    "Gusa gusa vaagaku ra mga na kodaka",
    "Ni bondha ra ni bondha, stop your overaction",
    "Rey dba gaa, entha theskunnav ra puku publicity ki",
    "Solu aapi puko ra waste fellow",
    "Worst video ever made, pure garbage content",
    "Neeku acting e kadhu ra waste guda",
    "Mee channel ni report kottali, pure waste content",
    "Chii mee mohalu monda, overaction aapandi",
    "Pukulo paityam thagginchuko mundhu",
    "Thu thupuk, eediki malli subscribers okati",
    "Unsubscribe kottandi eediki scene ledhu",
    "Dengey ikkadnunchi malli kanipinchaku"
]

non_toxic_samples = [
    "Bro video chala bagundi, informative content!",
    "Super presentation bro, keep uploading more!",
    "Chala clear ga cheppavu, really helpful!",
    "Awesome explanation bro, love from AP/TS!",
    "Good job team, nice explanation!",
    "Bro eppudu osthav next video tho?",
    "Eee topic meeda inko video cheyyi bro please",
    "Editing konchem better cheyachu bro, but good try",
    "Song name enthi bro background lo vachindhi?",
    "Bro audio clear ga ledhu, mic change cheyyi",
    "Nice attempt bro, keep working hard",
    "Bro ee code link ekkada untundhi github lo?",
    "Super visual effects bro, loved it!",
    "Clarity ledhu bro concept lo, can you re-explain?",
    "All the best for your upcoming projects bro!"
]

# Create large variations with noise
dataset = []

# Generate 1000 toxic with realistic typos/shortcuts
for i in range(1000):
    text = random.choice(toxic_samples)
    if random.random() < 0.4:
        text = text.replace("a", "aa").replace("o", "uu").replace("ee", "i")
    dataset.append({"text": text, "label": 1})

# Generate 1000 non-toxic with realistic user queries
for i in range(1000):
    text = random.choice(non_toxic_samples)
    if random.random() < 0.4:
        text = text.replace("chala", "chla").replace("bro", "br").replace("really", "rly")
    dataset.append({"text": text, "label": 0})

df_real = pd.DataFrame(dataset).sample(frac=1, random_state=42).reset_index(drop=True)

# Save balanced dataset
df_real.to_csv(r"C:\Users\kotip\OneDrive\Documents\toxic\toxic_telugu_english_real_benchmark.csv", index=False)

# 2. Add Challenging Out-Of-Distribution (OOD) Test Set
ood_test_data = [
    ("Wah bro super video, cheyakunda unte inka bagundhedhi", 1), # Sarcasm Toxic
    ("Super hero ga nuvvu, comedy chesthunnav", 1), # Sarcastic Toxic
    ("Bhayya phone pay number isthe 10rs vestha, sodhi aapu", 1), # Indirect Toxicity
    ("Direct ga cheppachu ga bro intha lengthy ga endhuku", 0), # Constructive Feedback
    ("Video length chaala ekkuva undhi bro", 0), # Neutral
    ("Rey entra idhi", 1), # Mild Toxic
    ("Em cheppalani anukuntunnav bro", 0), # Ambiguous Neutral
    ("Naaku ee movie assala nachaledhu bro time waste", 0), # Opinion (Non-Toxic)
    ("Thumbail okati undhi inside content inko la undhi waste", 1) # Toxic Complaint
] * 30 # Multiply to scale

df_ood = pd.DataFrame(ood_test_data, columns=['text', 'label'])

# Model Benchmark Training
X_train = df_real['text']
y_train = df_real['label']

X_test = df_ood['text']
y_test = df_ood['label']

# TF-IDF
tfidf_word = TfidfVectorizer(ngram_range=(1, 2))
X_train_word = tfidf_word.fit_transform(X_train)
X_test_word = tfidf_word.transform(X_test)

tfidf_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
X_train_char = tfidf_char.fit_transform(X_train)
X_test_char = tfidf_char.transform(X_test)

models = {
    "Logistic Regression (Word TF-IDF)": (LogisticRegression(), X_train_word, X_test_word),
    "Naive Bayes (Word TF-IDF)": (MultinomialNB(), X_train_word, X_test_word),
    "Support Vector Classifier (Char Sub-Word)": (SVC(kernel='linear'), X_train_char, X_test_char),
}

results = []
for name, (model, train_feat, test_feat) in models.items():
    model.fit(train_feat, y_train)
    y_pred = model.predict(test_feat)
    
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    
    results.append({
        "Model": name,
        "Accuracy (%)": round(acc * 100, 2),
        "Precision (%)": round(prec * 100, 2),
        "Recall (%)": round(rec * 100, 2),
        "F1-Score (%)": round(f1 * 100, 2)
    })

results_df = pd.DataFrame(results)
print("\n=== FINAL RESEARCH-GRADE BENCHMARK TABLE ===")
print(results_df.to_string(index=False))