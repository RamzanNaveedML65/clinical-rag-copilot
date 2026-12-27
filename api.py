import json, os, sys
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
sys.path.insert(0, str(Path(__file__).parent / "src"))
from clinrag.pipeline import Copilot

app, bot = FastAPI(title="Clinical RAG Copilot"), Copilot()

class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/ask")
def ask(query: Query, x_api_key: str = Header()):
    keys = json.loads(os.getenv("API_KEYS", "{}"))  # {"secret": "nurse"}
    if x_api_key not in keys:
        raise HTTPException(401, "Invalid API key")
    return bot.ask(query.question, keys[x_api_key])
