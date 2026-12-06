import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests


TOKEN_URL = "https://api.login.yahoo.com/oauth2/get_token"
AUTH_URL = "https://api.login.yahoo.com/oauth2/request_auth"


def authenticate_and_save(token_path: Path = Path("oauth2.json")) -> dict:
    client_id = os.environ["YAHOO_CLIENT_ID"]
    client_secret = os.environ["YAHOO_CLIENT_SECRET"]
    redirect_uri = os.environ.get("YAHOO_REDIRECT_URI", "https://localhost:8000")

    auth_link = (
        f"{AUTH_URL}?client_id={client_id}"
        f"&redirect_uri={redirect_uri}"
        f"&response_type=code"
    )

    print("\n1. Open this URL in your browser (make sure you're logged into Yahoo):")
    print(f"\n   {auth_link}\n")
    print("2. Click Agree. Your browser will redirect to localhost:8000 (it may show a connection error—that's normal).")
    print("3. Copy the ENTIRE URL from the browser address bar (or just the 'code' query parameter) and paste it below.\n")

    raw_input = input("Paste redirect URL or code: ").strip()

    if "code=" in raw_input:
        parsed = urlparse(raw_input)
        code = parse_qs(parsed.query).get("code", [raw_input])[0]
    else:
        code = raw_input

    resp = requests.post(
        TOKEN_URL,
        auth=(client_id, client_secret),
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    resp.raise_for_status()
    token_data = resp.json()

    payload = {
        "consumer_key": client_id,
        "consumer_secret": client_secret,
        "access_token": token_data["access_token"],
        "refresh_token": token_data["refresh_token"],
        "token_time": token_data.get("expires_in", 3600),
    }
    token_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved tokens to {token_path.resolve()}")
    return payload


if __name__ == "__main__":
    authenticate_and_save()
