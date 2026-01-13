import streamlit as st
import asyncio
import os
import json
import uuid
from qa_system.service import chat_service, init_bot, load_config, reload_model_config
from streamlit_local_storage import LocalStorage

# Initialize LocalStorage
localS = LocalStorage()

st.set_page_config(
    page_title="FRC Q&A Assistant", layout="wide", initial_sidebar_state="expanded"
)


@st.dialog("Model Configuration")
def config_dialog():
    # Try to load from LS, fallback to default
    ls_config = localS.getItem("model_config")
    if isinstance(ls_config, str):
        try:
            ls_config = json.loads(ls_config)
        except:
            ls_config = None

    default_config = load_config()

    # ls_config might be a dict or string depending on library behavior
    # usually it returns the parsed object if it was stored as JSON
    current_config = ls_config if ls_config else default_config

    with st.form("model_config_form"):
        base_url = st.text_input("Base URL", value=current_config.get("base_url", ""))
        api_key = st.text_input(
            "API Key", value=current_config.get("api_key", ""), type="password"
        )
        model_name = st.text_input(
            "Model Name", value=current_config.get("model_name", "")
        )

        if st.form_submit_button("Save Configuration"):
            new_config = {
                "base_url": base_url,
                "api_key": api_key,
                "model_name": model_name,
            }
            # Save to LocalStorage
            localS.setItem("model_config", new_config)

            # Apply to backend
            if reload_model_config(new_config):
                st.success("Saved & Reloaded!")
                st.rerun()
            else:
                st.error("Failed to update.")


# Initialize Logic
try:
    # Try to load config from LS on startup to init bot correctly
    # Note: localS.getItem might return None on first run, so init_bot uses defaults.
    # If LS has config, we will catch it in the main loop below and reload.
    init_bot()
except Exception as e:
    st.error(f"Failed to initialize bot: {e}")

# Check for LS config and apply if not already applied
ls_config = localS.getItem("model_config")
if ls_config and "config_loaded" not in st.session_state:
    if isinstance(ls_config, str):
        try:
            ls_config = json.loads(ls_config)
        except:
            pass
    reload_model_config(ls_config)
    st.session_state.config_loaded = True

# Session State Init
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []

if "chats" not in st.session_state:
    st.session_state.chats = {}

# Load chats from LS if not loaded
ls_chats = localS.getItem("chat_history")
if ls_chats and "chats_loaded" not in st.session_state:
    if isinstance(ls_chats, str):
        try:
            ls_chats = json.loads(ls_chats)
        except:
            ls_chats = {}
    st.session_state.chats = ls_chats
    st.session_state.chats_loaded = True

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
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Referenced Sources"):
                for i, src in enumerate(msg["sources"]):
                    st.markdown(
                        f"**Source {i+1}: {os.path.basename(src.get('source', 'Unknown'))}**"
                    )
                    st.text(src.get("content", "").strip()[:500] + "...")
        st.markdown(msg["content"])

# Input
if prompt := st.chat_input("Ask a question about FRC..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        # Placeholders in order: Sources (top), Status (middle/transient), Response (bottom)
        sources_placeholder = st.empty()
        status_placeholder = st.empty()
        response_placeholder = st.empty()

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
                            # Display sources immediately when available
                            if final_sources:
                                with sources_placeholder.container():
                                    with st.expander(
                                        "📚 Referenced Sources", expanded=True
                                    ):
                                        for i, src in enumerate(final_sources):
                                            st.markdown(
                                                f"**Source {i+1}: {os.path.basename(src.get('source', 'Unknown'))}**"
                                            )
                                            st.text(
                                                src.get("content", "").strip()[:500]
                                                + "..."
                                            )
                    elif isinstance(chunk, str):
                        full_text += chunk
                        response_placeholder.markdown(full_text + "▌")
                return full_text, final_sources

            # Run the async stream
            response_text, sources = asyncio.run(run_chat_stream())

            # Finalize display
            response_placeholder.markdown(response_text)
            status_placeholder.empty()

            # Re-render sources in final state (collapsed or same)
            # We don't need to append them at bottom anymore since they are at top
            if sources:
                with sources_placeholder.container():
                    with st.expander("📚 Referenced Sources", expanded=False):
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
            localS.setItem("chat_history", st.session_state.chats)
        except Exception as e:
            st.error(f"An error occurred: {e}")
