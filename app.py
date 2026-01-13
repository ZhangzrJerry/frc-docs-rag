import streamlit as st
import asyncio
import os
import json
import uuid
from qa_system.service import chat_service, init_bot, load_config, reload_model_config

# Config
HISTORY_DIR = "chat_history"
os.makedirs(HISTORY_DIR, exist_ok=True)

st.set_page_config(
    page_title="FRC Q&A Assistant", layout="wide", initial_sidebar_state="expanded"
)


@st.dialog("Model Configuration")
def config_dialog():
    config = load_config()
    with st.form("model_config_form"):
        base_url = st.text_input("Base URL", value=config.get("base_url", ""))
        api_key = st.text_input(
            "API Key", value=config.get("api_key", ""), type="password"
        )
        model_name = st.text_input("Model Name", value=config.get("model_name", ""))

        if st.form_submit_button("Save Configuration"):
            new_config = {
                "base_url": base_url,
                "api_key": api_key,
                "model_name": model_name,
            }
            if reload_model_config(new_config):
                st.success("Saved & Reloaded!")
                st.rerun()
            else:
                st.error("Failed to update.")


# Initialize Logic
try:
    init_bot()
except Exception as e:
    st.error(f"Failed to initialize bot: {e}")

# Session State Init
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []

if "chats" not in st.session_state:
    st.session_state.chats = {}
    # Load existing chats
    for f in os.listdir(HISTORY_DIR):
        if f.endswith(".json"):
            try:
                with open(os.path.join(HISTORY_DIR, f), "r", encoding="utf-8") as file:
                    data = json.load(file)
                    st.session_state.chats[f.replace(".json", "")] = data
            except:
                pass

# Sidebar
with st.sidebar:
    st.title("💬 Chat History")
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    if st.button("⚙️ Model Configuration", use_container_width=True):
        config_dialog()

    st.divider()

    # Sort chats by ID (timestamp-ish if UUID, but mostly random. Better to track timestamp)
    # Reverse sort to show newest first (assuming UUIDs or filenames correlate roughly with creation time, or just simple reverse)
    # A better way would be to store metadata. For now, simple reverse list.
    sorted_ids = list(st.session_state.chats.keys())
    sorted_ids.reverse()

    for cid in sorted_ids:
        data = st.session_state.chats[cid]
        if not data:
            continue

        # Get title from first user message
        title = "New Chat"
        for m in data:
            if m["role"] == "user":
                title = m["content"][:25] + "..."
                break

        # Highlight active chat
        type_ = "primary" if cid == st.session_state.session_id else "secondary"
        if st.button(title, key=cid, use_container_width=True, type=type_):
            st.session_state.session_id = cid
            st.session_state.messages = data
            st.rerun()

# Main Chat Interface
st.title("🤖 FRC Q&A Assistant")

# Display Messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Referenced Sources"):
                for i, src in enumerate(msg["sources"]):
                    st.markdown(
                        f"**Source {i+1}: {os.path.basename(src.get('source', 'Unknown'))}**"
                    )
                    st.text(src.get("content", "").strip()[:500] + "...")

# Input
if prompt := st.chat_input("Ask a question about FRC..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        status_placeholder = st.empty()

        try:
            # Helper to run async generator in sync Streamlit
            async def run_chat_stream():
                full_text = ""
                final_sources = []
                # Pass session_id and history (excluding current prompt)
                history = st.session_state.messages[:-1]
                async for chunk in chat_service(
                    prompt, st.session_state.session_id, history
                ):
                    if isinstance(chunk, dict):
                        if chunk.get("type") == "status":
                            status_placeholder.status(chunk["content"], state="running")
                        elif chunk.get("type") == "sources":
                            final_sources = chunk["data"]
                    elif isinstance(chunk, str):
                        full_text += chunk
                        response_placeholder.markdown(full_text + "▌")
                return full_text, final_sources

            # Run the async stream
            response_text, sources = asyncio.run(run_chat_stream())

            # Finalize display
            response_placeholder.markdown(response_text)
            status_placeholder.empty()

            if sources:
                with st.expander("📚 Referenced Sources"):
                    for i, src in enumerate(sources):
                        st.markdown(
                            f"**Source {i+1}: {os.path.basename(src.get('source', 'Unknown'))}**"
                        )
                        st.text(src.get("content", "").strip()[:500] + "...")

            # Save to history
            st.session_state.messages.append(
                {"role": "assistant", "content": response_text, "sources": sources}
            )

            # Persist to disk
            st.session_state.chats[st.session_state.session_id] = (
                st.session_state.messages
            )
            with open(
                os.path.join(HISTORY_DIR, f"{st.session_state.session_id}.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(st.session_state.messages, f, ensure_ascii=False, indent=2)
        except Exception as e:
            st.error(f"An error occurred: {e}")
