import agentscope
from agentscope.agent import UserAgent, ReActAgent
from agentscope.model import OpenAIChatModel
from agentscope.formatter import OpenAIChatFormatter
from agentscope.tool import Toolkit, ToolResponse
from agentscope.message import Msg
from qa_system.keyword_retrieval import KeywordRetrieval
import os
import asyncio

# Initialize Knowledge Base
base_knowledge_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "knowledge")
)
docs_paths = [
    os.path.join(base_knowledge_path, r"frc-docs\source\docs"),
    os.path.join(base_knowledge_path, r"AdvantageKit\docs\docs"),
    os.path.join(base_knowledge_path, r"AdvantageScope\docs\docs"),
    os.path.join(base_knowledge_path, r"Choreo\docs"),
    os.path.join(base_knowledge_path, r"Phoenix5-Documentation\source"),
    os.path.join(base_knowledge_path, r"Phoenix6-Documentation\source\docs"),
    os.path.join(base_knowledge_path, r"photonvision\docs\source\docs"),
]
kr = KeywordRetrieval(docs_paths)


def setup_knowledge():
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
        results = kr.retrieve(query)
        content = "\n\n".join(
            [f"Source: {res['source']}\nContent: {res['content']}" for res in results]
        )
        if not content:
            content = "No relevant information found."

        # Use raw dict with type to satisfy formatter
        return ToolResponse(content=[{"type": "text", "text": content}])
    except Exception as e:
        return ToolResponse(
            content=[{"type": "text", "text": f"Error retrieving knowledge: {str(e)}"}]
        )


async def main():
    # Init AgentScope environment
    agentscope.init(project="FRC-QA", name="QA_System")

    # Load Knowledge
    print("Initializing Knowledge Base...")
    setup_knowledge()
    print("Knowledge Base Initialized.")

    # Define Tools
    toolkit = Toolkit()
    toolkit.register_tool_function(retrieve_knowledge)

    # Initialize Model
    model = OpenAIChatModel(
        model_name="qwen2.5-coder-14b-instruct",
        api_key="EMPTY",
        client_kwargs={"base_url": "http://127.0.0.1:1234/v1"},
    )

    # Initialize Agent
    assistant_agent = ReActAgent(
        name="Assistant",
        sys_prompt="You are a helpful assistant for FRC (First Robotics Competition). "
        "When a user asks a question, you MUST use the `retrieve_knowledge` tool to find information from the documentation. "
        "Read the retrieved content carefully and answer the user's question based on it. "
        "If the retrieved content is not relevant, say so.",
        model=model,
        formatter=OpenAIChatFormatter(),
        toolkit=toolkit,
    )

    user_agent = UserAgent()

    # Run loop
    msg = None
    while True:
        msg = await user_agent(msg)
        if msg.content.strip().lower() == "exit":
            break
        msg = await assistant_agent(msg)


if __name__ == "__main__":
    asyncio.run(main())
