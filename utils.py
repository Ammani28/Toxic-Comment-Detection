import os
import requests
from dotenv import load_dotenv

load_dotenv()


def delete_instagram_comment(comment_id, access_token):
    
    url = f"https://graph.facebook.com/v21.0/{comment_id}"
    params = {"access_token": access_token}

    try:
        response = requests.delete(url, params=params)
        result = response.json()

        if result.get("success"):
            print(f"Successfully deleted comment: {comment_id}")
        else:
            print(f"Failed to delete: {result}")

    except Exception as e:
        print(f"Error in deletion: {e}")