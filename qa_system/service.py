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
assistant_agent = None
kr = None
_is_initialized = False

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

        results = kr.retrieve(query)

        # Store results in context if available
        if ctx is not None:
            ctx.extend(results)

        content = "\n\n".join(
            [f"Source: {res['source']}\nContent: {res['content']}" for res in results]
        )
        if not content:
            content = "No relevant information found."

        return ToolResponse(content=[{"type": "text", "text": content}])
    except Exception as e:
        return ToolResponse(
            content=[{"type": "text", "text": f"Error retrieving knowledge: {str(e)}"}]
        )


def init_bot():
    global assistant_agent, _is_initialized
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
    model = OpenAIChatModel(
        model_name="qwen2.5-coder-14b-instruct",
        api_key="EMPTY",
        client_kwargs={"base_url": "http://127.0.0.1:1234/v1"},
    )

    # Init Agent
    assistant_agent = ReActAgent(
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
    _is_initialized = True


async def chat_service(user_query: str):
    """
    Process a user query and return the answer and sources.
    """
    if not _is_initialized:
        init_bot()

    # Create a new list for this turn's retrieval results
    retrieved_docs = []
    token = current_retrieval_context.set(retrieved_docs)

    try:
        msg = Msg(name="User", content=user_query, role="user")
        response = await assistant_agent(msg)

        # retrieved_docs is populated by the tool call side-effect
        unique_sources = []
        seen = set()
        for doc in retrieved_docs:
            src = doc.get("source", "Unknown")
            if src not in seen:
                seen.add(src)
                unique_sources.append(doc)

        # Fix for AgentScope 1.0 returning list of dicts for OpenAIChatFormatter
        content = response.content
        if (
            isinstance(content, list)
            and len(content) > 0
            and isinstance(content[0], dict)
        ):
            # Extract text from [{'type': 'text', 'text': '...'}]
            text_parts = [
                item.get("text", "") for item in content if item.get("type") == "text"
            ]
            content = "".join(text_parts)

        return content, unique_sources
    finally:
        current_retrieval_context.reset(token)
