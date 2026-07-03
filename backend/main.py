# Step1: Setup FastAPI backend
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from backend.ai_agent import answer

app = FastAPI()

allowed_origins = os.environ.get("FRONTEND_URL", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[allowed_origins] if allowed_origins != "*" else ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Step2: Receive and validate request from Frontend
class Query(BaseModel):
    message: str


@app.post("/ask")
async def ask(query: Query):
    return {"response": answer(query.message)}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=True)