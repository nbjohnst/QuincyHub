import time
import requests
from datetime import datetime

HUB_URL = "http://hub:8000/blob/ping"

def main():
    print("QuinCy Blob simulator starting up...")
    while True:
        payload = {
            "source": "blob-unitizer-line-v0",
            "message": "unit detected (simulated)",
            "timestamp": datetime.utcnow().isoformat()
        }
        try:
            r = requests.post(HUB_URL, json=payload, timeout=5)
            print(f"[BLOB → HUB] status={r.status_code} response={r.json()}")
        except Exception as e:
            print(f"[ERROR] could not reach hub: {e}")

        time.sleep(5)

if __name__ == "__main__":
    main()
