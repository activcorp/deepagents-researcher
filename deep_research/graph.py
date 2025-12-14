from typing import TypedDict, Annotated, List, Union
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from deep_research.tools import search_pubmed_and_ingest, query_evidence_rag
from langgraph.prebuilt import create_react_agent
import operator
import os

# --- State Definition ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    next_step: str
    evidence_ids: List[str] # To track what we've found

# --- Nodes ---

# Initialize LLM
# Check if DEEPSEEK_API_KEY is present
api_key = os.environ.get("DEEPSEEK_API_KEY")
base_url = "https://api.deepseek.com" # Standard Deepseek API URL

if api_key:
    llm = ChatOpenAI(
        model="deepseek-chat",
        api_key=api_key,
        base_url=base_url,
        temperature=0
    )
else:
    # Fallback to standard OpenAI if no specific Deepseek key
    llm = ChatOpenAI(model="gpt-4o", temperature=0)


def supervisor_node(state: AgentState):
    """
    The Orchestrator. Analyzes the conversation state and routes.
    """
    messages = state['messages']

    # Simple logic to determine state.
    # We ask the LLM to decide the next step based on the conversation history.

    system_prompt = """You are the Supervisor of a biomedical research system.
Your goal is to manage the research process.
You have two workers:
1. "Researcher": Searches PubMed and ingests evidence.
2. "Writer": Queries the evidence and writes the final report.

Routing Logic:
- If no research has been done or evidence is insufficient, route to "Researcher".
- If sufficient evidence exists to answer the user's query, route to "Writer".
- If the Writer has produced a final report (look for "FINAL REPORT" or similar in the messages from the Writer), output "FINISH".

IMPORTANT: The Researcher CANNOT write the final report. If the Researcher says they found evidence, you MUST route to "Writer" next.

Return ONLY one word: "Researcher", "Writer", or "FINISH".
"""

    response = llm.invoke([SystemMessage(content=system_prompt)] + messages)
    decision = response.content.strip()

    # Fallback logic if LLM is chatty
    if "Researcher" in decision:
        return {"next_step": "Researcher"}
    elif "Writer" in decision:
        return {"next_step": "Writer"}
    elif "FINISH" in decision:
        return {"next_step": "FINISH"}
    else:
        # Default to Researcher if unclear
        return {"next_step": "Researcher"}

def researcher_node(state: AgentState):
    """
    The Researcher. Uses tools to find and ingest info.
    """
    # System prompt for Researcher to restrict it
    researcher_prompt = SystemMessage(content="""You are the Researcher.
Your ONLY task is to find biomedical evidence using the `search_pubmed_and_ingest` tool.
DO NOT answer the user's question directly.
DO NOT write a report.
Just find the evidence and report back what you found (e.g., "I ingested 5 articles about X").
Once you have ingested sufficient evidence, stop and just report the summary of what was ingested.
""")

    # We create the agent without state_modifier
    researcher_agent = create_react_agent(llm, tools=[search_pubmed_and_ingest])

    # We prepend the prompt to the messages
    messages = [researcher_prompt] + state['messages']

    # Force the agent to act as a researcher
    result = researcher_agent.invoke({"messages": messages})

    # We must only return the NEW messages.
    # result['messages'] contains the full history passed in + new messages.
    # The input 'messages' length is len(messages).
    # So the new messages are result['messages'][len(messages):]
    new_messages = result['messages'][len(messages):]

    return {"messages": new_messages}

def writer_node(state: AgentState):
    """
    The Writer. Queries RAG and writes report.
    """
    writer_agent = create_react_agent(llm, tools=[query_evidence_rag])

    # Add a system prompt for the writer to enforce strict citation
    writer_system_message = SystemMessage(content="""You are the Writer.
Your task is to answer the user's question using ONLY the evidence found in the database.
You DO NOT have internet access. You must use the `query_evidence_rag` tool to find information.

STRICT RULES:
1. Every claim must be cited using the exact citation string provided by the RAG tool.
2. If the RAG tool does not return a citation for a fact, DO NOT include that fact.
3. Output the final response in strict Markdown.
4. Include a "References" section at the end listing the unique PMIDs/citations used.
""")

    # We need to make sure the writer sees the original goal
    messages = [writer_system_message] + state['messages']

    result = writer_agent.invoke({"messages": messages})

    new_messages = result['messages'][len(messages):]

    return {"messages": new_messages}

# --- Graph Construction ---

workflow = StateGraph(AgentState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Researcher", researcher_node)
workflow.add_node("Writer", writer_node)

workflow.set_entry_point("Supervisor")

# Conditional edges based on 'next_step' in state
workflow.add_conditional_edges(
    "Supervisor",
    lambda state: state['next_step'],
    {
        "Researcher": "Researcher",
        "Writer": "Writer",
        "FINISH": END
    }
)

# Workers go back to Supervisor to check if more work is needed
workflow.add_edge("Researcher", "Supervisor")
workflow.add_edge("Writer", "Supervisor")

graph = workflow.compile()
