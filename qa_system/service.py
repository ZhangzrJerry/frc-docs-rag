import agentscope
from agentscope.agent import ReActAgent
from agentscope.model import OpenAIChatModel
from agentscope.formatter import OpenAIChatFormatter
from agentscope.tool import Toolkit, ToolResponse
from agentscope.message import Msg
from qa_system.keyword_retrieval import KeywordRetrieval
import os
import asyncio
import json

# Global components
session_agents = {}
kr = None
_is_initialized = False
model = None
toolkit = None

# We use a global list to capture retrieval results for the current turn.
# Note: In a production multi-user env, this should be context-local.
# For a local single-user Streamlit app, this is acceptable if we clear it before each turn.
# However, Streamlit is multi-threaded if multiple tabs are open.
# We will use a context var to be safe.
from contextvars import ContextVar

current_retrieval_context = ContextVar("current_retrieval_context", default=None)


def setup_knowledge():
    global kr
    base_knowledge_path = r"d:\Projects\FRC-QA\knowledge"
    docs_paths = [
        os.path.join(base_knowledge_path, r"frc-docs\source\docs"),
        os.path.join(base_knowledge_path, r"AdvantageKit\docs\docs"),
        os.path.join(base_knowledge_path, r"AdvantageScope\docs\docs"),
        os.path.join(base_knowledge_path, r"Choreo\docs"),
        os.path.join(base_knowledge_path, r"Phoenix5-Documentation\source"),
        os.path.join(base_knowledge_path, r"Phoenix6-Documentation\source\docs"),
        os.path.join(base_knowledge_path, r"photonvision\docs\source\docs"),
    ]
    if kr is None:
        kr = KeywordRetrieval(docs_paths)
    if not kr.documents:
        kr.load_data()


from agentscope.pipeline import stream_printing_messages


def retrieve_knowledge(query: str) -> ToolResponse:
    """
    Retrieve knowledge from the FRC documentation based on keywords.

    Args:
        query (str): The query string to search for.

    Returns:
        ToolResponse: The retrieved documents content.
    """
    try:
        # Check if we have a context to store results
        ctx = current_retrieval_context.get()

        # KeywordRetrieval.retrieve now returns ToolResponse
        response = kr.retrieve(query)

        # Store results in context if available
        if ctx is not None and hasattr(response, "raw"):
            ctx.extend(response.raw)

        return response
    except Exception as e:
        return ToolResponse(content=f"Error retrieving knowledge: {str(e)}")


def init_bot():
    global model, toolkit, _is_initialized
    if _is_initialized:
        return

    # Init AgentScope
    try:
        if (
            not agentscope.agents
        ):  # Basic check if already initialized (internal API might differ)
            agentscope.init(project="FRC-QA", name="QA_Streamlit")
        else:
            pass
    except:
        # Fallback if check fails or init throws
        try:
            agentscope.init(project="FRC-QA", name="QA_Streamlit")
        except:
            pass

    setup_knowledge()

    # Define Tools
    toolkit = Toolkit()
    toolkit.register_tool_function(retrieve_knowledge)

    # Init Model
    config = load_config()
    model = OpenAIChatModel(
        model_name=config.get("model_name", "qwen2.5-coder-14b-instruct"),
        api_key=config.get("api_key", "EMPTY"),
        client_kwargs={"base_url": config.get("base_url", "http://127.0.0.1:1234/v1")},
        stream=True,  # Enable streaming
    )

    _is_initialized = True


def load_config():
    """Load model configuration from json file."""
    config_path = os.path.join(os.path.dirname(__file__), "model_config.json")
    default_config = {
        "model_name": "qwen2.5-coder-14b-instruct",
        "api_key": "EMPTY",
        "base_url": "http://127.0.0.1:1234/v1",
    }

    try:
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                # Handle list format from original file or dict format
                if isinstance(data, list) and len(data) > 0:
                    item = data[0]
                    return {
                        "model_name": item.get(
                            "model_name", default_config["model_name"]
                        ),
                        "api_key": item.get("api_key", default_config["api_key"]),
                        "base_url": item.get("client_args", {}).get(
                            "base_url", default_config["base_url"]
                        ),
                    }
                elif isinstance(data, dict):
                    return data
    except Exception as e:
        print(f"Error loading config: {e}")

    return default_config


def reload_model_config(new_config: dict):
    """
    Update model configuration and reset agents.
    new_config should contain: model_name, api_key, base_url
    """
    global model, session_agents

    # Update config file
    config_path = os.path.join(os.path.dirname(__file__), "model_config.json")
    try:
        # Save as single dict for simplicity in this new version
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(new_config, f, indent=4)
    except Exception as e:
        print(f"Error saving config: {e}")
        return False

    # Re-init model
    try:
        model = OpenAIChatModel(
            model_name=new_config.get("model_name"),
            api_key=new_config.get("api_key"),
            client_kwargs={"base_url": new_config.get("base_url")},
            stream=True,
        )

        # Clear all session agents to force recreation with new model
        session_agents.clear()
        return True
    except Exception as e:
        print(f"Error re-initializing model: {e}")
        return False


async def get_agent(session_id: str, history: list = None):
    """
    Get or create an agent for the given session_id.
    If creating a new agent and history is provided, populate its memory.
    """
    if session_id in session_agents:
        return session_agents[session_id]

    # Create new agent
    agent = ReActAgent(
        name="Assistant",
        sys_prompt="You are a helpful assistant for FRC (First Robotics Competition). "
        "For any technical question (e.g., wiring, programming, rules, CAN, motors), you MUST use the `retrieve_knowledge` tool to search the documentation FIRST. "
        "Even if you know the answer, you MUST verify it with the documentation. "
        "Only answer based on the retrieved information. "
        "If the user is just chatting (e.g., greetings, insults, nonsense) and NOT asking technical questions, then respond naturally without tools. "
        "If the user is rude, politely de-escalate. "
        "Do NOT output raw JSON format like [{'type': 'text', ...}]. Just output the plain text answer.",
        model=model,
        formatter=OpenAIChatFormatter(),
        toolkit=toolkit,
    )

    # Restore memory if provided
    if history:
        for msg_data in history:
            role = msg_data.get("role")
            content = msg_data.get("content")
            # Skip invalid messages
            if not role or not content:
                continue

            name = "User" if role == "user" else "Assistant"
            # Handle list content (old format) or string
            if isinstance(content, list):
                # Flatten if needed, but usually history is string from app.py
                pass

            # Construct Msg
            msg = Msg(name=name, content=content, role=role)
            # Await memory addition (InMemoryMemory.add is async in AgentScope)
            if asyncio.iscoroutinefunction(agent.memory.add):
                await agent.memory.add(msg)
            else:
                agent.memory.add(msg)

    session_agents[session_id] = agent
    return agent


async def chat_service(user_query: str, session_id: str, history: list = None):
    """
    Process a user query and return the answer and sources.
    Yields chunks of text and finally a list of sources.
    """
    if not _is_initialized:
        init_bot()

    # Get session-specific agent
    agent = await get_agent(session_id, history)

    # Create a new list for this turn's retrieval results
    retrieved_docs = []
    token = current_retrieval_context.set(retrieved_docs)

    try:
        msg = Msg(name="User", content=user_query, role="user")

        last_msg_id = None
        last_content_len = 0

        # Use stream_printing_messages to get chunks
        async for chunk, is_last in stream_printing_messages(
            agents=[agent], coroutine_task=agent(msg)
        ):

            # Reset delta tracking if new message starts
            if chunk.id != last_msg_id:
                last_msg_id = chunk.id
                last_content_len = 0

            # Check if this is a tool call (optional: yield status)
            if hasattr(chunk, "tool_calls") and chunk.tool_calls:
                yield {"type": "status", "content": "Searching documentation..."}
                # We don't yield tool call content to user usually

            # Stream content if it's from assistant and not a tool call (usually)
            if chunk.role == "assistant" and chunk.content:
                # Extract text content
                content = chunk.content
                text = ""
                if isinstance(content, list):
                    text = "".join(
                        [c.get("text", "") for c in content if c.get("type") == "text"]
                    )
                else:
                    text = str(content)

                # Calculate delta
                if len(text) > last_content_len:
                    delta = text[last_content_len:]
                    last_content_len = len(text)
                    yield delta

        # retrieved_docs is populated by the tool call side-effect
        unique_sources = []
        seen = set()
        for doc in retrieved_docs:
            src = doc.get("source", "Unknown")
            if src not in seen:
                seen.add(src)
                unique_sources.append(doc)

        yield {"type": "sources", "data": unique_sources}

    finally:
        current_retrieval_context.reset(token)
