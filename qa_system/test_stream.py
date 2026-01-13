import asyncio
import os
from agentscope.agent import ReActAgent
from agentscope.model import OpenAIChatModel
from agentscope.formatter import OpenAIChatFormatter
from agentscope.tool import Toolkit
from agentscope.message import Msg
from qa_system.keyword_retrieval import KeywordRetrieval


from agentscope.pipeline import stream_printing_messages
from agentscope.tool import ToolResponse


# Mock retrieval to avoid loading heavy index
def mock_retrieve(query):
    return ToolResponse(
        status="success", content="Mock retrieval result: The count is 1, 2, 3, 4, 5."
    )


async def main():
    toolkit = Toolkit()
    toolkit.register_tool_function(mock_retrieve)

    model = OpenAIChatModel(
        model_name="qwen2.5-coder-14b-instruct",
        api_key="EMPTY",
        client_kwargs={"base_url": "http://127.0.0.1:1234/v1"},
        stream=True,  # Enable streaming
    )

    agent = ReActAgent(
        name="Assistant",
        sys_prompt="You are a helpful assistant. If asked about counting, use the mock_retrieve tool.",
        model=model,
        formatter=OpenAIChatFormatter(),
        toolkit=toolkit,
    )

    # Disable console output to see if we can capture it
    agent.set_console_output_enabled(enabled=False)

    msg = Msg(
        name="User", content="Please count from 1 to 5 using the tool.", role="user"
    )

    print("Calling agent with stream_printing_messages...")

    step = 0
    async for chunk, is_last in stream_printing_messages(
        agents=[agent], coroutine_task=agent(msg)
    ):
        step += 1
        # Inspect chunk structure
        content = chunk.content
        text = ""
        if isinstance(content, list):
            text = "".join(
                [c.get("text", "") for c in content if c.get("type") == "text"]
            )
        else:
            text = str(content)

        tool_calls_count = 0
        if hasattr(chunk, "tool_calls") and chunk.tool_calls:
            tool_calls_count = len(chunk.tool_calls)

        print(
            f"Step {step} | Name: {chunk.name} | Role: {chunk.role} | Content: {text[:50]}... | Tool Calls: {tool_calls_count}"
        )


if __name__ == "__main__":
    asyncio.run(main())
