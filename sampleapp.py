"""Streamlit demo for CogCanvas + Groq chat + memory (extract/retrieve).

How it works (loop):
1) User sends a message
2) ContextHandler retrieves relevant memory artifacts from CogCanvas
3) ContextHandler calls Groq LLM with injected memory context
4) Assistant reply is displayed
5) (user, assistant) turn is sent to CogCanvas.extract() to update memory

Run:
  pip install streamlit python-dotenv openai
  streamlit run app.py

Env (.env):
  GROQ_API_KEY=...
  GROQ_API_BASE=https://api.groq.com/openai/v1
  OPENAI_API_KEY=...               # embeddings if needed by CogCanvas
  LLM_BACKEND=groq                 # if CogCanvas uses env selection
  EXTRACTOR_MODEL=openai/gpt-oss-20b

Notes:
- This assumes your CogCanvas package is installed and your GroqBackend is wired in.
- If your Canvas initialization requires explicit params, pass them in ContextHandler.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# CogCanvas
from cogcanvas import Canvas


# -----------------------------
# ContextHandler
# -----------------------------

@dataclass
class RetrievedArtifact:
    type: str
    content: str
    quote: str
    score: float


class ContextHandler:
    """Orchestrates:
    - Retrieve relevant memory from CogCanvas
    - Call LLM (Groq OpenAI-compatible)
    - Extract artifacts back into CogCanvas

    This is the single class your UI (Streamlit) calls.
    """

    def __init__(
        self,
        canvas: Optional[Canvas] = None,
        groq_model: str = "openai/gpt-oss-20b",
        temperature: float = 0.2,
        max_tokens: int = 800,
        system_prompt: str = (
            "You are a helpful project assistant. "
            "Use the provided Memory Artifacts as authoritative context when relevant. "
            "If memory conflicts with the user, ask a clarifying question."
        ),
    ):
        load_dotenv()

        # --- CogCanvas instance ---
        self.canvas = canvas or Canvas()

        # --- Groq LLM client ---
        groq_key = os.getenv("GROQ_API_KEY")
        groq_base = os.getenv("GROQ_API_BASE", "https://api.groq.com/openai/v1")
        if not groq_key:
            raise ValueError("Missing GROQ_API_KEY in env")

        self.llm = OpenAI(api_key=groq_key, base_url=groq_base)

        self.groq_model = groq_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    # -------------------------
    # 1) call_llm
    # -------------------------
    def call_llm(self, user_input: str, memory_context: str = "") -> str:
        """Call Groq LLM to generate assistant response."""

        messages = [
            {"role": "system", "content": self.system_prompt},
        ]

        if memory_context.strip():
            messages.append(
                {
                    "role": "system",
                    "content": "Memory Artifacts (use if relevant):\n" + memory_context,
                }
            )

        messages.append({"role": "user", "content": user_input})

        resp = self.llm.chat.completions.create(
            model=self.groq_model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        return resp.choices[0].message.content

    # -------------------------
    # 2) extract
    # -------------------------
    def extract(self, user: str, assistant: str):
        """Store artifacts from this turn into CogCanvas."""
        return self.canvas.extract(user=user, assistant=assistant)

    # -------------------------
    # 3) retrieve
    # -------------------------
    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedArtifact]:
        """Retrieve relevant artifacts from CogCanvas."""
        results = self.canvas.retrieve(query, top_k=top_k)

        artifacts: List[RetrievedArtifact] = []
        for i, obj in enumerate(results.objects):
            score = 0.0
            if getattr(results, "scores", None) and i < len(results.scores):
                score = float(results.scores[i])

            artifacts.append(
                RetrievedArtifact(
                    type=obj.type.value,
                    content=obj.content,
                    quote=getattr(obj, "quote", ""),
                    score=score,
                ))

        return artifacts

    # -------------------------
    # End-to-end chat step
    # -------------------------
    def chat(self, user_input: str, retrieve_top_k: int = 5) -> Dict[str, Any]:
        """One full step:
        - retrieve memory
        - call llm
        - extract memory

        Returns dict with assistant text + retrieved artifacts.
        """

        retrieved = self.retrieve(user_input, top_k=retrieve_top_k)

        # Build a memory context block for the LLM
        # (You can change this format as you like)
        memory_lines = []
        for art in retrieved:
            memory_lines.append(
                f"- [{art.type}] {art.content}\n  quote: {art.quote}"
            )
        memory_context = "\n".join(memory_lines)

        assistant_text = self.call_llm(user_input=user_input, memory_context=memory_context)

        # Update memory store with the new turn
        extraction_result = self.extract(user=user_input, assistant=assistant_text)

        return {
            "assistant": assistant_text,
            "retrieved": retrieved,
            "memory_context": memory_context,
            "extraction_result": extraction_result,
        }


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title="Fixing AI Amnesia: Practical Memory for Long Conversations  Demo", layout="wide")

st.title("🧠 Fixing AI Amnesia: Practical Memory for Long Conversations Demo (Groq + Extract/Retrieve)")

# Sidebar controls
with st.sidebar:
    st.header("Settings")

    groq_model = st.text_input("Groq model", value="openai/gpt-oss-20b")
    retrieve_top_k = st.slider("Retrieve Top-K", min_value=1, max_value=15, value=5)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
    max_tokens = st.slider("Max tokens", min_value=128, max_value=2000, value=800, step=64)

    show_memory_panel = st.checkbox("Show retrieved memory panel", value=True)
    show_injected_context = st.checkbox("Show injected context", value=False)


# Initialize handler once
if "handler" not in st.session_state:
    try:
        st.session_state.handler = ContextHandler(
            groq_model=groq_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        st.session_state.messages = []
        st.session_state.last_retrieved = []
        st.session_state.last_injected_context = ""
    except Exception as e:
        st.error(f"Failed to initialize ContextHandler: {e}")
        st.stop()

# If settings changed, update handler runtime params (no re-init)
handler: ContextHandler = st.session_state.handler
handler.groq_model = groq_model
handler.temperature = temperature
handler.max_tokens = max_tokens


# Layout: chat + memory view
col_chat, col_mem = st.columns([2, 1], gap="large")

with col_chat:
    st.subheader("💬 Chat")

    # Render messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_text = st.chat_input("Type your message...")

    if user_text:
        # Show user message
        st.session_state.messages.append({"role": "user", "content": user_text})
        with st.chat_message("user"):
            st.markdown(user_text)

        # Run handler pipeline
        with st.chat_message("assistant"):
            with st.spinner("Thinking + retrieving memory..."):
                out = handler.chat(user_input=user_text, retrieve_top_k=retrieve_top_k)

            assistant_text = out["assistant"]
            st.markdown(assistant_text)

        # Persist assistant message
        st.session_state.messages.append({"role": "assistant", "content": assistant_text})

        # Persist retrieved memory for panel display
        st.session_state.last_retrieved = out["retrieved"]
        st.session_state.last_injected_context = out["memory_context"]


with col_mem:
    st.subheader("🗂️ Memory")

    if not show_memory_panel:
        st.info("Memory panel hidden. Enable it from sidebar.")
    else:
        retrieved = st.session_state.get("last_retrieved", [])

        if not retrieved:
            st.caption("No retrieval yet. Ask a question to see artifacts.")
        else:
            for art in retrieved:
                st.markdown(
                    f"**[{art.type}]** (score: `{art.score:.3f}`)\n\n"
                    f"- {art.content}\n\n"
                    f"> {art.quote}"
                )
                st.divider()

    if show_injected_context:
        st.subheader("🧩 Injected Context")
        st.code(st.session_state.get("last_injected_context", ""), language="markdown")


# Footer actions
st.markdown("---")
col_a, col_b, col_c = st.columns([1, 1, 2])

with col_a:
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_retrieved = []
        st.session_state.last_injected_context = ""
        st.rerun()

with col_b:
    if st.button("📊 Canvas stats", use_container_width=True):
        try:
            stats = handler.canvas.stats()
            st.toast(f"Objects: {stats.get('total_objects')} | Turns: {stats.get('turn_count')}")
        except Exception as e:
            st.toast(f"Stats error: {e}")

with col_c:
    st.caption(
        "Demo flow: retrieve → call LLM (with memory) → extract → store. "
        "Use the right panel to see what memory the agent is using."
    )
