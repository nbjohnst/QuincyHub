import json
import requests

HUB_URL = "http://quincy_hub:8000/blob/log"
JSON_FILE = "pallet_log.json"


def main():
    with open(JSON_FILE, "r") as f:
        payload = json.load(f)

    resp = requests.post(HUB_URL, json=payload, timeout=5)
    print("Status:", resp.status_code)
    print("Response:", resp.text)


if __name__ == "__main__":
    main()
