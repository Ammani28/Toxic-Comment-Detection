import requests

# Graph API Explorer lo 'Save' kottaka vachina kotha token ni ikkada pettu
TOKEN = "EAAT3nSlZB2f4BQ9iD61ZAiNi3BpwPf9xAOil5LZBOBKuBfa26ZBJZBThZAKsWhAYVIcE2rLCpGLAIRpJaDfkK66VRYySg7QlZCCtQTwhr3ZAEMLwg85xN05HPNEwr5b0tQ0BTdQQWsYT4JoUL2lZAI8GwqhZAwO8U4zXZC7qlG08TScrniFprZAf2KiTQSWBCbyPFH3ZCkI6FnfUs2JrmOzKUkv6JGZCZBB79PMcNCEjl8rDHq7D2yEvgwckMfkLR6dXWSusHBNbooHzGIGBoqhyODKbZBvBZBSjT"


def find_my_ids():
    # Instagram Business Account details lakkodaniki URL
    url = f"https://graph.facebook.com/v25.0/me/accounts?fields=name,access_token,instagram_business_account{{id,name}}&access_token={TOKEN}"
    try:
        response = requests.get(url)
        data = response.json()
        print("\n--- PROJECT CONNECTION STATUS ---")

        if "data" in data and len(data["data"]) > 0:
            for page in data["data"]:
                print(f"\nPage Name: {page.get('name')}")
                print(f"Final Page Token: {page.get('access_token')}")

                if "instagram_business_account" in page:
                    insta = page["instagram_business_account"]
                    print(f"!!! SUCCESS !!!")
                    print(f"Instagram ID: {insta.get('id')}")
                    print(f"Instagram Account Name: {insta.get('name')}")
                else:
                    print(
                        "Instagram not linked properly. Review your Facebook Page settings."
                    )
        else:
            print("No data found. Permissions refresh chesi malli try cheyi.")
            print(f"DEBUG: {data}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    find_my_ids()