import os
import time
import requests
from moderation import detect_toxic_comment
from dotenv import load_dotenv
load_dotenv()  

ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN", "").strip()


INSTA_ID = "17841475916761655"

def delete_instagram_comment(comment_id, token):
    
    url = f"https://graph.facebook.com/v21.0/{comment_id}"
    params = {"access_token": token}
    try:
        response = requests.delete(url, params=params)
        res_data = response.json()
        if res_data.get("success"):
            print(f"-> [SUCCESS] Comment ID: {comment_id} deleted successfully from Instagram!")
        else:
            print(f"-> [FAILED] Could not delete comment. Response: {res_data}")
    except Exception as e:
        print(f"-> [ERROR] Delete function crashed: {e}")

def get_latest_comments():
    if not ACCESS_TOKEN:
        print("\n[!] ALERT: INSTAGRAM_ACCESS_TOKEN doesn't set please set up the settings.")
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
        print(f"Error: {e}")

def process_comment(comment):
    c_id = comment["id"]
    text = comment["text"]

    is_toxic = detect_toxic_comment(text)
    print(f"Checking: '{text}' | Toxic: {is_toxic}")

    if is_toxic:
        print(f"!!! ALERT: Toxic comment found! Deleting ID: {c_id}")
        delete_instagram_comment(c_id, ACCESS_TOKEN)

if __name__ == "__main__":
    print(f"System Online. @8585.siri is being monitored...")
    while True:
        get_latest_comments()
        
        time.sleep(30)