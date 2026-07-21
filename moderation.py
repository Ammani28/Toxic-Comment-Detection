import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "./rakshaka_ai_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval() 



def clean_and_normalize_text(text):
    text = text.lower()
    
    # 1. కేవలం అక్షరాలు (a-z) మరియు అంకెలు (0-9) మాత్రమే ఉంచి, మిగతా స్పెషల్ క్యారెక్టర్స్ ($, _, @, *, etc) అన్నిటినీ తీసేస్తుంది
    text = re.sub(r'[^a-z0-9 ]', '', text)
    
    leet_dict = {
        'w': 'v', '0': 'o', '4': 'a', '3': 'e', '1': 'i', 
        'l': 'i', '8': 'b', '7': 't', '5': 's', '9': 'g'
    }
    translation_table = str.maketrans(leet_dict)
    text = text.translate(translation_table)
    
    return text

def detect_toxic_comment(text):
    try:
        clean_text = clean_and_normalize_text(text)
        
        
        if len(clean_text) <= 2 or not clean_text.strip():
            return False

        
        toxic_roots = ['vedav', 'vedhav', 'boku', 'lanja', 'kodak', 'na kod']
        
        
        has_toxic_root = any(root in clean_text for root in toxic_roots)

        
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
            prediction = torch.argmax(logits, dim=-1).item()

        
        if (prediction == 0 and has_toxic_root) or has_toxic_root:
            print(f"🔴 [DELETE ACTION] Real Toxic Match: '{text}'")
            return True
        else:
            
            print(f"🟢 [KEEP SAFE] Comment Allowed: '{text}'")
            return False

    except Exception as e:
        print(f"❌ Error: {e}")
        
    return False