"""
Generator: retrieves relevant medical context from the vector store, then
calls the Groq LLM to produce a patient-friendly explanation.
"""
from ..llm.groq_client import chat
from .retriever import retrieve

# Groq model to use for generation
MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 1024

SYSTEM_PROMPT = (
    "You are a knowledgeable medical assistant specializing in dermatology. "
    "When given a detected skin condition and reference material, you provide "
    "clear, patient-friendly explanations based ONLY on the supplied context."
)

PROMPT_TEMPLATE = """\
Detected condition: {condition}

Reference material:
{context}

Structure your response with these three sections:
1. **What it is** — A plain-language description of the condition.
2. **Common causes / triggers** — Key risk factors or triggers.
3. **Recommended next steps** — What the patient should do (e.g., consult a \
dermatologist, OTC options, lifestyle changes).

If the reference material does not contain enough information about this \
specific condition, say so clearly and recommend the patient consult a doctor.
"""


def _format_context(chunks: list[str]) -> str:
    return "\n\n---\n\n".join(chunks)


def generate_response(condition: str) -> str:
    """
    Given a skin condition name (from the classifier), retrieve context from
    the vector store and return a structured Groq-generated explanation.
    """
    query = f"{condition} skin disease symptoms causes treatment management"
    chunks = retrieve(query, k=5)
    context = _format_context(chunks)

    user_prompt = PROMPT_TEMPLATE.format(condition=condition, context=context)

    return chat(
        user_prompt,
        model=MODEL,
        system=SYSTEM_PROMPT,
    )
