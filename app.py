"""
app.py — FastAPI wrapper around logic.py

Endpoints
---------
GET  /health        → uptime probe
GET  /chat          → usage hint
POST /classify      → returns {"analysis": 0|1} from {"message"}
POST /chat          → returns the final assistant reply as a plain HTML string

Contract (role is a STRING)
---------------------------
• POST /chat body has:
    - message: string (current user message; not inside history)
    - history: optional array of past turns (oldest → newest)
        * each item: { role: string, content: string }
        * role must be "user" or "assistant" (string, case-insensitive)

Note on Swagger "Example Value":
• We set a single request-body example so the UI shows TWO history items, with the
  first object being {"role":"user","content":"string"} and the second "assistant".
"""

from typing import List, Optional, Dict
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from logic import answer_question, needs_retrieval


# ─────────────── Schemas ─────────────── #
class ChatMessage(BaseModel):
    # role is a STRING; allowed values are "user" or "assistant"
    role: str = Field(
        ...,
        description='Past turn role as string: "user" or "assistant".',
        pattern=r"^(user|assistant)$",  # documents allowed values in schema (still a string)
    )
    content: str = Field(..., description="Exact text/HTML of that past turn.")

    # Normalize and validate role values (be forgiving on case)
    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, v):
        v = str(v).strip().lower()
        if v not in ("user", "assistant"):
            raise ValueError('role must be "user" or "assistant"')
        return v


class ChatRequest(BaseModel):
    message: str = Field(..., description="Current user message (the new input to answer now).")
    history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Optional chat history of past turns only (oldest→newest). Items may be 'user' or 'assistant'.",
    )


class ClassifyRequest(BaseModel):
    message: str = Field(..., description="Current user message (no history needed).")


class ClassifyResponse(BaseModel):
    analysis: int = Field(..., description="1 = retrieval/deep analysis, 0 = quick chat.")


# ─────────────── App setup ────────────── #
app = FastAPI(title="EmdadAI Chat API", version="1.3.9")

# Open CORS for demo purposes; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


# ─────────────── Routes ───────────────── #
@app.get("/health", tags=["infra"])
async def health():
    return {"status": "ok"}


@app.get("/chat", tags=["chat"])
async def chat_get_info():
    # Keep this textual to avoid clutter in docs
    return {
        "detail": (
            "POST a JSON body to /chat with fields: message (string) and optional history "
            "(array of past turns). Each history item has: role (string: 'user' or 'assistant') "
            "and content (string). Use POST /classify with {message} to quickly get {analysis}."
        )
    }


@app.post("/classify", response_model=ClassifyResponse, tags=["chat"])
async def classify_endpoint(req: ClassifyRequest):
    """Quick decision endpoint: returns the retrieval flag (0/1)."""
    try:
        flag = 1 if needs_retrieval(req.message) else 0
        return ClassifyResponse(analysis=flag)
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/chat", response_class=PlainTextResponse, tags=["chat"])
async def chat_endpoint(
    # Single explicit example so Swagger shows TWO history objects with the first being "user".
    req: ChatRequest = Body(
        ...,
        example={
            "message": "string",
            "history": [
                {"role": "user", "content": "string"},
                {"role": "assistant", "content": "string"}
            ]
        }
    )
):
    """
    Main chat endpoint.
    Returns the assistant's reply as a plain HTML string (no JSON wrapper).
    """
    try:
        hist: List[Dict[str, str]] = [m.model_dump() for m in (req.history or [])]
        reply = answer_question(req.message, history=hist)
        # Support both shapes from logic.py (dict or str)
        if isinstance(reply, dict):
            return reply.get("message", "")
        return reply
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))