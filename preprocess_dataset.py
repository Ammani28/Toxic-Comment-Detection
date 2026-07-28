import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 1. Load Dataset
df = pd.read_csv(r"C:\Users\kotip\OneDrive\Documents\toxic\toxic_telugu_english_dataset.csv")

# Clean column names & drop duplicates
df['text'] = df['text'].astype(str).str.strip()
df = df.drop_duplicates(subset=['text']).reset_index(drop=True)

print(f"Total Unique Rows: {len(df)}")
print("Class Distribution:\n", df['label'].value_counts())

# 2. Simple Train-Test Split (Baseline Evaluation)
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# 3. Vectorization (TF-IDF)
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Baseline Model Training
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# 5. Evaluate
y_pred = model.predict(X_test_vec)
print("\n--- Baseline Model Metrics ---")
print(classification_report(y_test, y_pred))