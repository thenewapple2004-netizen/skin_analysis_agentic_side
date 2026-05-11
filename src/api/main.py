"""
FastAPI backend.

Your camera script (inference_cam.py) calls POST /analyze with the
predicted condition label. This server runs RAG and returns a
patient-friendly explanation.

Endpoints
---------
  POST /analyze  — First call: RAG + LLM explanation for a condition.
  POST /chat     — Follow-up: context-aware multi-turn conversation.

Start the server:
    uvicorn src.api.main:app --reload --port 8000
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..rag.generator import generate_response
from ..llm.groq_client import chat_with_history

CHAT_SYSTEM = (
    "You are a knowledgeable dermatology assistant. "
    "The user has already received an initial analysis of their skin condition. "
    "Answer their follow-up questions clearly and concisely, staying focused on "
    "dermatology topics. If a question is outside your knowledge, say so honestly "
    "and recommend they consult a qualified dermatologist."
)

app = FastAPI(
    title="Skin Analysis RAG API",
    description="Classifies skin conditions and returns evidence-based explanations from medical literature.",
    version="1.0.0",
)


# ─── Schemas ──────────────────────────────────────────────────────────────────

class AnalysisRequest(BaseModel):
    condition: str = Field(..., description="Predicted skin condition label from the classifier.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Classifier confidence score (0–1).")


class AnalysisResponse(BaseModel):
    condition: str
    confidence: float
    explanation: str


class Message(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str


class ChatRequest(BaseModel):
    condition: str = Field(..., description="The original condition for context.")
    messages: list[Message] = Field(..., description="Full conversation history including the latest user message.")


class ChatResponse(BaseModel):
    reply: str


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", tags=["utility"])
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalysisResponse, tags=["rag"])
def analyze(req: AnalysisRequest):
    """RAG-based initial explanation for a detected skin condition."""
    if not req.condition.strip():
        raise HTTPException(status_code=400, detail="`condition` must not be empty.")
    explanation = generate_response(req.condition)
    return AnalysisResponse(
        condition=req.condition,
        confidence=req.confidence,
        explanation=explanation,
    )


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat_endpoint(req: ChatRequest):
    """Context-aware follow-up chat. Send the full message history each time."""
    if not req.messages:
        raise HTTPException(status_code=400, detail="`messages` must not be empty.")

    # Inject the condition into the system prompt so the LLM always has context
    system = (
        f"{CHAT_SYSTEM}\n\n"
        f"The patient's detected condition is: {req.condition}."
    )
    history = [{"role": m.role, "content": m.content} for m in req.messages]
    reply = chat_with_history(history, system=system)
    return ChatResponse(reply=reply)
