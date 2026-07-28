import os
import re
import uuid
import datetime
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from rapidfuzz import fuzz

MODEL_PATH = "./rakshaka_ai_model"

print("🤖 Loading Rakshaka-AI Model Engine...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Canonical Seed Root Slangs
SEED_TOXIC_ROOTS = [
    "vedava", "bondha", "dengey", "lanja", "munda", 
    "boku", "pooku", "erri", "picha", "konda"
]

def generate_deletion_id():
    """
    Generates a unique audit trackable deletion ID (e.g., DEL-20260725-A8F19B2C)
    """
    timestamp_prefix = datetime.datetime.now().strftime("%Y%m%d")
    unique_suffix = uuid.uuid4().hex[:8].upper()
    return f"DEL-{timestamp_prefix}-{unique_suffix}"


def clean_and_normalize_text(text):
    text = text.lower().strip()
    
    # 1. Leetspeak mapping
    leet_dict = {
        '0': 'o', '1': 'i', '3': 'e', '4': 'a', '@': 'a', 
        '$': 's', '7': 't', '5': 's', '9': 'g', '8': 'b', 'w': 'v'
    }
    text = text.translate(str.maketrans(leet_dict))
    
    # 2. Remove unwanted non-alphanumeric noise
    text = re.sub(r'[^a-z0-9\s]', '', text)
    
    # 3. Phonetic Aspirated Consonant Normalization (dh -> d, th -> t, bh -> b)
    text = re.sub(r'dh', 'd', text)   # 'vedhava' -> 'vedava'
    text = re.sub(r'th', 't', text)   # 'pukth' -> 'pukt'
    text = re.sub(r'bh', 'b', text)   # 'bhav' -> 'bav'
    text = re.sub(r'njh', 'nj', text) # 'lanjha' -> 'lanja'
    
    # 4. Controlled Squashing
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    
    # Vowel alignment
    text = re.sub(r'oo', 'o', text)
    text = re.sub(r'ee', 'i', text)
    
    return text.strip()


def calculate_phonetic_matching_score(clean_text, threshold=82.0):
    words = clean_text.split()
    max_score = 0.0
    matched_root = None
    
    for word in words:
        for root in SEED_TOXIC_ROOTS:
            score = max(fuzz.ratio(word, root), fuzz.partial_ratio(word, root))
            if score > max_score:
                max_score = score
                matched_root = root
                
    if max_score >= threshold:
        return True, max_score, matched_root
    return False, max_score, None


def detect_toxic_comment(text, comment_id=None):
    try:
        clean_text = clean_and_normalize_text(text)
        
        if len(clean_text) <= 2 or not clean_text.strip():
            return {"is_toxic": False, "status": "ALLOWED", "confidence": 0.0}

        # --- PHASE 1: Dynamic Phonetic Similarity Score Check ---
        is_phonetic_toxic, score, match_term = calculate_phonetic_matching_score(clean_text)
        if is_phonetic_toxic:
            deletion_id = generate_deletion_id()
            print(f"🔴 [DELETE ACTION] [{deletion_id}] Toxic Detected via Phonetic Score ({score:.1f}% Match with '{match_term}'): '{text}'")
            return {
                "is_toxic": True,
                "deletion_id": deletion_id,
                "confidence": score,
                "detection_engine": "Phase-1 Phonetic Fuzzy Engine",
                "matched_term": match_term,
                "cleaned_text": clean_text
            }

        # --- PHASE 2: XLM-RoBERTa Deep Contextual Model Inference ---
        inputs = tokenizer(
            clean_text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=64
        )
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=-1)
            prediction = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][prediction].item() * 100

        if prediction == 1:
            deletion_id = generate_deletion_id()
            print(f"🔴 [DELETE ACTION] [{deletion_id}] Toxic Detected via XLM-R ({confidence:.1f}%): '{text}'")
            return {
                "is_toxic": True,
                "deletion_id": deletion_id,
                "confidence": confidence,
                "detection_engine": "Phase-2 XLM-RoBERTa Transformer",
                "cleaned_text": clean_text
            }
        else:
            print(f"🟢 [KEEP SAFE] Comment Allowed ({confidence:.1f}%): '{text}'")
            return {
                "is_toxic": False,
                "status": "ALLOWED",
                "confidence": confidence,
                "cleaned_text": clean_text
            }

    except Exception as e:
        print(f"❌ Error in Moderation Pipeline: {e}")
        return {"is_toxic": False, "status": "ERROR", "error": str(e)}