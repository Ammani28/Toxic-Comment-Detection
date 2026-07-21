import os
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_PATH = "./rakshaka_ai_model" 

print("⏳ Model running... Loading Rakshaka AI model in the background, please wait for 5 seconds...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    print("✅ Rakshaka AI model loaded successfully! Ready for scanning.")
except Exception as e:
    print(f"❌ Error: Model folder not found! Please check the folder name. \nDetails: {e}")


def is_toxic_comment(text):
    
    try:

        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=64)
        
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            prediction = torch.argmax(logits, dim=-1).item()
        
        
        return prediction == 1
    except Exception as e:
        
        return False


if __name__ == "__main__":
    print("\n🚀 Rakshaka AI model is running...")
    
    
    sample_comments = [
        "Superb post bro, chala bagundi video", 
        "Orey wasteguda neeku dheniki ra ee cutting",  
        "Thu nee janma, nuvvu oka boku gadivi ra",      
        "Nee work chala baaga నచ్చింది anna 👍"
    ]
    
    print("\n🎯 --- AI Decisions ---")
    for comment in sample_comments:
        if is_toxic_comment(comment):
            print(f"Comment: '{comment}' \n👉 Decision: ❌ TOXIC (Delete unwanted comment!)\n" + "-"*40)
        else:
            print(f"Comment: '{comment}' \n👉 Decision: ✅ CLEAN (Keep the comment!)\n" + "-"*40)

    