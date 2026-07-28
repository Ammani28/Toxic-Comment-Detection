import os
import time
import requests
from moderation import detect_toxic_comment
from dotenv import load_dotenv

load_dotenv()  

ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN", "").strip()
INSTA_ID = "17841475916761655"

# 1. Custom Telugu-English Abusive Words List (Layer 1 Fallback - All Lowercase)
TOXIC_KEYWORDS = [
    'dengey', 'dengali', 'sodhi', 'solu', 'vedhava', 'wedava', 'vedava', 'poda', 'podi', 'podiya', 
    'boku', 'puku', 'modda', 'lanja', 'cutting', 'wasteguda', 'thu'
]

# Processed comments set to prevent repeated API calls
processed_toxic_ids = set()

def delete_instagram_comment(comment_id, token):
    url = f"https://graph.facebook.com/v21.0/{comment_id}"
    params = {"access_token": token}
    try:
        response = requests.delete(url, params=params)
        res_data = response.json()
        if res_data.get("success"):
            print(f"-> [SUCCESS] Comment ID: {comment_id} deleted successfully from Instagram!")
            processed_toxic_ids.add(comment_id)
        else:
            print(f"-> [FAILED] Could not delete comment. Response: {res_data}")
    except Exception as e:
        print(f"-> [ERROR] Delete function crashed: {e}")

def check_hybrid_toxicity(text):
    text_lower = text.lower().strip()
    
    # Layer 1: Rule-Based Keyword Check (Instant Match)
    for word in TOXIC_KEYWORDS:
        if word in text_lower.split() or word in text_lower:
            return True, "Layer-1 Keyword Match"
            
    # Layer 2: Machine Learning Model Check
    try:
        result = detect_toxic_comment(text)
        
        # If result is a dict (e.g., {'is_toxic': True/False, ...})
        if isinstance(result, dict):
            return result.get("is_toxic", False), result.get("detection_engine", "Phase-2 Model")
        
        # If result is directly a boolean (True/False)
        return bool(result), "Phase-2 Model"
        
    except Exception as e:
        print(f"⚠️ Model prediction error: {e}")
        return False, "Error Fallback"

def process_comment(comment):
    c_id = comment["id"]
    text = comment["text"]

    # Already processed/deleted comment check
    if c_id in processed_toxic_ids:
        return

    is_toxic, engine = check_hybrid_toxicity(text)
    print(f"Checking: '{text}' | Toxic: {is_toxic} (Via {engine})")

    if is_toxic:
        print(f"🔴 [DELETE ACTION] Toxic comment match found: '{text}'")
        print(f"!!! ALERT: Deleting Comment ID: {c_id}")
        delete_instagram_comment(c_id, ACCESS_TOKEN)
    else:
        print(f"🟢 [KEEP SAFE] Comment Allowed: '{text}'")

def get_latest_comments():
    if not ACCESS_TOKEN:
        print("\n[!] ALERT: INSTAGRAM_ACCESS_TOKEN isn't set. Please setup .env settings.")
        return

    url = f"https://graph.facebook.com/v21.0/{INSTA_ID}/media?fields=comments{{id,text}}"
    params = {"access_token": ACCESS_TOKEN}
    try:
        response = requests.get(url, params=params)
        data = response.json()

        if "data" in data:
            print(f"\n--- Monitoring @8585.siri (ID: {INSTA_ID}) ---")
            for media in data["data"]:
                if "comments" in media:
                    for comment in media["comments"]["data"]:
                        process_comment(comment)
        else:
            print(f"\n[!] Error or No Data: {data}")
            print("Token expired or invalid.")

    except Exception as e:
        print(f"Error fetching comments: {e}")

if __name__ == "__main__":
    print(f"🚀 System Online. @8585.siri is being monitored every 10 seconds...")
    while True:
        try:
            get_latest_comments()
            time.sleep(10)  # Checks every 10 seconds
        except KeyboardInterrupt:
            print("\n🛑 Monitoring stopped by user.")
            break
        except Exception as e:
            print(f"\n⚠️ Unexpected loop error: {e}")
            time.sleep(10)