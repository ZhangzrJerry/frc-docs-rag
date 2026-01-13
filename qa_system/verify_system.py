import agentscope
from agentscope.agent import ReActAgent
from agentscope.model import OpenAIChatModel
from agentscope.formatter import OpenAIChatFormatter
from agentscope.tool import Toolkit, ToolResponse
from agentscope.message import Msg, TextBlock
from qa_system.keyword_retrieval import KeywordRetrieval
import os
import asyncio

# Initialize Knowledge Base
base_knowledge_path = r"d:\Projects\FRC-QA\knowledge"
docs_paths = [
    os.path.join(base_knowledge_path, r"frc-docs\source\docs"),
    os.path.join(base_knowledge_path, r"AdvantageKit\docs\docs"),
    os.path.join(base_knowledge_path, r"AdvantageScope\docs\docs"),
    os.path.join(base_knowledge_path, r"Choreo\docs"),
    os.path.join(base_knowledge_path, r"Phoenix5-Documentation\source"),
    os.path.join(base_knowledge_path, r"Phoenix6-Documentation\source\docs"),
    os.path.join(base_knowledge_path, r"photonvision\docs\source\docs")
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
    agentscope.init(project="FRC-QA", name="QA_Verify")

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
        sys_prompt="You are a helpful assistant for FRC. Use `retrieve_knowledge` to answer.",
        model=model,
        formatter=OpenAIChatFormatter(),
        toolkit=toolkit,
    )

    # Test Message
    question = "What is the wiring best practice for CAN bus?"
    print(f"\nQuestion: {question}")
    msg = Msg(name="User", content=question, role="user")

    response = await assistant_agent(msg)
    print("\nResponse:")
    print(response.content)


if __name__ == "__main__":
    asyncio.run(main())
