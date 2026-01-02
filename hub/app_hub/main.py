from fastapi import FastAPI, Body
from pydantic import BaseModel
from datetime import datetime
import os
import json

app = FastAPI(title="QuinCy Hub v0")


class BlobPing(BaseModel):
    source: str
    message: str
    timestamp: datetime | None = None


@app.get("/")
def root():
    return {"status": "ok", "service": "quincy-hub", "time": datetime.utcnow()}


@app.post("/blob/ping")
def blob_ping(payload: BlobPing):
    print(f"[BLOB-PING] {payload.source}: {payload.message} @ {payload.timestamp}")
    return {"received": True, "at": datetime.utcnow()}


@app.post("/blob/log")
async def receive_blob_log(payload: dict = Body(...)):
    print("[BLOB-LOG] received payload:", payload)

    # Optional: save latest payload to /logs/blob_log_latest.json
    try:
        os.makedirs("/logs", exist_ok=True)
        with open("/logs/blob_log_latest.json", "w") as f:
            json.dump(payload, f, indent=2)
    except Exception as e:
        print("[BLOB-LOG] error writing log:", e)

    units = payload.get("units", [])
    return {"status": "ok", "units_received": len(units)}

