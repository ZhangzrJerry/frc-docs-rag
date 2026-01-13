
import asyncio
from qa_system.service import chat_service, init_bot

async def main():
    print("Initializing bot...")
    init_bot()
    print("Bot initialized.")
    
    query = "What is the wiring best practice for CAN bus?"
    print(f"Query: {query}")
    
    response, sources = await chat_service(query)
    
    print("\n--- Response ---")
    print(response)
    
    print("\n--- Sources ---")
    print(f"Found {len(sources)} sources.")
    for src in sources:
        print(f"- {src.get('source', 'Unknown')}")

if __name__ == "__main__":
    asyncio.run(main())
