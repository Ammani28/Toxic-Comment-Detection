import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# 1. Load Augmented Dataset
df = pd.read_csv(r"C:\Users\kotip\OneDrive\Documents\toxic\toxic_telugu_english_scaled_1k.csv")
df['text'] = df['text'].astype(str).str.strip()

# Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

print(f"Dataset Size: {len(df)} samples")
print(f"Training Size: {len(X_train)} | Testing Size: {len(X_test)}\n")

# 2. Vectorization Strategies
# Word-level TF-IDF
tfidf_word = TfidfVectorizer(ngram_range=(1, 2))
X_train_word = tfidf_word.fit_transform(X_train)
X_test_word = tfidf_word.transform(X_test)

# Sub-word Char-level TF-IDF (Phonetic & Typo Failsafe)
tfidf_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
X_train_char = tfidf_char.fit_transform(X_train)
X_test_char = tfidf_char.transform(X_test)

models = {
    "Logistic Regression (Word TF-IDF)": (LogisticRegression(), X_train_word, X_test_word),
    "Naive Bayes (Word TF-IDF)": (MultinomialNB(), X_train_word, X_test_word),
    "Support Vector Classifier (Char Sub-Word)": (SVC(kernel='linear'), X_train_char, X_test_char),
}

# 3. Evaluate All Models
results = []
for name, (model, train_feat, test_feat) in models.items():
    model.fit(train_feat, y_train)
    y_pred = model.predict(test_feat)
    
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    
    results.append({
        "Model": name,
        "Accuracy": round(acc * 100, 2),
        "Precision": round(prec * 100, 2),
        "Recall": round(rec * 100, 2),
        "F1-Score": round(f1 * 100, 2)
    })

# Output Table
results_df = pd.DataFrame(results)
print("=== RESEARCH MODEL BENCHMARK TABLE ===")
print(results_df.to_string(index=False))