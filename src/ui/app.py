"""
Streamlit frontend — Skin Analysis Assistant with follow-up chat.

Run from the project root:
    streamlit run src/ui/app.py
"""
import requests
import streamlit as st

API_URL = "http://localhost:8000"

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Analysis Assistant",
    page_icon="🔬",
    layout="wide",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Header gradient */
    .app-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
    }
    .app-header h1 { margin: 0; font-size: 2rem; font-weight: 700; }
    .app-header p  { margin: 0.4rem 0 0; opacity: 0.75; font-size: 1rem; }

    /* Explanation card */
    .explanation-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d2137 100%);
        border: 1px solid #2a5298;
        border-radius: 12px;
        padding: 1.5rem;
        color: #e8f4fd;
        margin-bottom: 1.5rem;
    }
    .condition-badge {
        display: inline-block;
        background: #2a5298;
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }

    /* Chat bubbles */
    .chat-user {
        background: #1e3a5f;
        border-left: 3px solid #4a90d9;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #e8f4fd;
    }
    .chat-assistant {
        background: #0d1f35;
        border-left: 3px solid #27ae60;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        color: #e8f4fd;
    }
    .chat-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.6;
        margin-bottom: 0.3rem;
    }

    /* Divider */
    .section-divider {
        border: none;
        border-top: 1px solid #2a3a50;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─── Session state init ───────────────────────────────────────────────────────
if "explanation" not in st.session_state:
    st.session_state.explanation = None
if "condition" not in st.session_state:
    st.session_state.condition = ""
if "confidence" not in st.session_state:
    st.session_state.confidence = 1.0
# chat_history: list of {"role": "user"|"assistant", "content": str}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>🔬 Skin Analysis Assistant</h1>
    <p>Evidence-based explanations powered by medical literature & Groq LLM</p>
</div>
""", unsafe_allow_html=True)

# ─── Layout: left = input, right = output ─────────────────────────────────────
col_input, col_output = st.columns([1, 2], gap="large")

# ── Left panel ──────────────────────────────────────────────────────────────
with col_input:
    st.subheader("📋 Analysis Input")

    uploaded = st.file_uploader("Skin image (optional)", type=["png", "jpg", "jpeg"])
    if uploaded:
        st.image(uploaded, use_container_width=True)

    condition = st.text_input(
        "Detected condition",
        placeholder="e.g. Eczema, Psoriasis, Tinea Versicolor",
        key="condition_input",
    )
    confidence_pct = st.slider("Classifier confidence (%)", 0, 100, 90)

    analyze_btn = st.button("🔍 Get Explanation", type="primary", use_container_width=True)

    if analyze_btn:
        if not condition.strip():
            st.error("Enter a condition name before analyzing.")
        else:
            with st.spinner("Retrieving medical context and generating explanation…"):
                try:
                    resp = requests.post(
                        f"{API_URL}/analyze",
                        json={"condition": condition, "confidence": confidence_pct / 100},
                        timeout=60,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    # Store in session state and reset chat history
                    st.session_state.explanation = data["explanation"]
                    st.session_state.condition   = data["condition"]
                    st.session_state.confidence  = data["confidence"]
                    st.session_state.chat_history = []
                except requests.exceptions.ConnectionError:
                    st.error("Cannot reach the API. Start it with:\n`uvicorn src.api.main:app --reload`")
                except requests.exceptions.HTTPError as e:
                    st.error(f"API error {e.response.status_code}: {e.response.text}")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")

    # Clear button
    if st.session_state.explanation:
        if st.button("🗑️ Clear & Start Over", use_container_width=True):
            st.session_state.explanation  = None
            st.session_state.condition    = ""
            st.session_state.confidence   = 1.0
            st.session_state.chat_history = []
            st.rerun()

# ── Right panel ─────────────────────────────────────────────────────────────
with col_output:
    if st.session_state.explanation is None:
        st.info("Fill in the condition name on the left and click **Get Explanation**.")
    else:
        # ── Initial explanation card ─────────────────────────────────────
        st.markdown(
            f'<div class="condition-badge">🏷️ {st.session_state.condition} &nbsp;·&nbsp; '
            f'{st.session_state.confidence * 100:.0f}% confidence</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="explanation-card">{st.session_state.explanation}</div>',
            unsafe_allow_html=True,
        )

        # ── Chat follow-up section ───────────────────────────────────────
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.subheader("💬 Follow-up Questions")
        st.caption("Ask anything about this condition — the assistant remembers the conversation.")

        # Render chat history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user"><div class="chat-label">You</div>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-assistant"><div class="chat-label">Assistant</div>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )

        # Chat input
        user_question = st.chat_input("Ask a follow-up question…")
        if user_question:
            # Append the new user message to history
            st.session_state.chat_history.append({"role": "user", "content": user_question})

            with st.spinner("Thinking…"):
                try:
                    resp = requests.post(
                        f"{API_URL}/chat",
                        json={
                            "condition": st.session_state.condition,
                            "messages": st.session_state.chat_history,
                        },
                        timeout=60,
                    )
                    resp.raise_for_status()
                    assistant_reply = resp.json()["reply"]
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": assistant_reply}
                    )
                except requests.exceptions.ConnectionError:
                    st.session_state.chat_history.pop()  # remove the user msg on failure
                    st.error("API server is not reachable.")
                except Exception as e:
                    st.session_state.chat_history.pop()
                    st.error(f"Error: {e}")

            st.rerun()

        # Clear chat history only (keep explanation)
        if st.session_state.chat_history:
            if st.button("🗑️ Clear chat history", use_container_width=False):
                st.session_state.chat_history = []
                st.rerun()
