import os
import sys

# Ensure we can import from the current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from deep_research.graph import graph
from deep_research.database import setup_sqlite
from langchain_core.messages import HumanMessage, AIMessage

def main():
    # Setup database
    setup_sqlite()

    # Check for API Key
    if "DEEPSEEK_API_KEY" not in os.environ:
        print("Error: DEEPSEEK_API_KEY environment variable not set.")

    query = "Latest research on CRISPR off-target effects"
    print(f"Starting research on: {query}")
    print("-" * 50)

    initial_state = {
        "messages": [HumanMessage(content=f"Research the following topic and generate a fully cited report: {query}")],
        "next_step": "",
        "evidence_ids": []
    }

    # Run the graph
    try:
        for output in graph.stream(initial_state):
            for key, value in output.items():
                print(f"--- Node: {key} ---")

                # Print the last message content to see what the agent/supervisor said
                if "messages" in value and value["messages"]:
                    last_msg = value["messages"][-1]
                    # If it's a list (which sometimes happens in LangGraph), get the last one
                    if isinstance(last_msg, list):
                        last_msg = last_msg[-1]

                    content_preview = last_msg.content[:200] if hasattr(last_msg, 'content') else str(last_msg)
                    print(f"[{key} Output]: {content_preview}...")

                if key == "Supervisor":
                    if "next_step" in value:
                        print(f"Supervisor Decision: {value['next_step']}")

                if key == "Writer":
                     if "messages" in value and value["messages"]:
                         last_msg = value["messages"][-1]
                         print("\nFINAL REPORT:\n")
                         print(last_msg.content)
    except Exception as e:
        print(f"An error occurred during execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
