import os
import hmac
import hashlib

import httpx
from fastapi import FastAPI, Request, HTTPException

app = FastAPI()

SECRET = os.environ["GITHUB_WEBHOOK_SECRET"]
PREFECT_API_URL = "http://127.0.0.1:4200/api"


@app.get("/")
def home():
    return {"message": "Webhook receiver is running"}


@app.post("/webhook")
async def github_webhook(request: Request):
    body = await request.body()

    signature = request.headers.get("X-Hub-Signature-256", "")

    expected_signature = "sha256=" + hmac.new(
        SECRET.encode(),
        body,
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        raise HTTPException(
            status_code=403,
            detail="Invalid signature",
        )

    event = request.headers.get("X-GitHub-Event")

    if event != "push":
        return {"message": "Event ignored"}

    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{PREFECT_API_URL}/deployments/name/code/code"
        )
        response.raise_for_status()

        deployment_id = response.json()["id"]

        response = await client.post(
            f"{PREFECT_API_URL}/deployments/"
            f"{deployment_id}/create_flow_run",
            json={},
        )
        response.raise_for_status()

    return {
        "message": "Prefect flow triggered",
        "flow_run_id": response.json()["id"],
    }
