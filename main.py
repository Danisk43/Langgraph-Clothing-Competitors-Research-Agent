import os
from typing import Dict, Any, List, TypedDict
from dotenv import load_dotenv
from tavily import TavilyClient
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# Setup Tavily
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY is required in .env file")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is required in .env file")

tavily = TavilyClient(api_key=TAVILY_API_KEY)

# Define state
class AgentState(TypedDict):
    messages: List[Dict[str, Any]]
    location: str
    stores: List[Dict[str, str]]
    report: str

def search_competitors(location: str):
    query = f"Top clothing stores near {location} with reviews, ratings, busiest hours"
    resp = tavily.search(query=query, max_results=5)
    stores = []
    for itm in resp.get("results", []):
        stores.append({
            "title": itm.get("title", ""),
            "url": itm.get("url", ""),
            "snippet": itm.get("content", "")
        })
    return stores

def format_report(stores: list) -> str:
    if not stores:
        return "No competitor data found."
    text = "🧾 Competitor Report\n\n"
    for i, s in enumerate(stores, start=1):
        text += f"{i}. {s.get('title')}\n"
        if s.get("url"):
            text += f"   URL: {s['url']}\n"
        text += f"   Info: {s.get('snippet')}\n\n"
    text += "💡 Insights: Analyze patterns, time promotions, etc.\n"
    return text

def search_node(state: AgentState) -> AgentState:
    """Node to search for competitors."""
    location = state["location"]
    stores = search_competitors(location)
    return {
        "messages": state["messages"],
        "location": location,
        "stores": stores,
        "report": ""
    }

def format_node(state: AgentState) -> AgentState:
    """Node to format the report."""
    report = format_report(state["stores"])
    return {
        "messages": state["messages"],
        "location": state["location"],
        "stores": state["stores"],
        "report": report
    }

def respond_node(state: AgentState) -> AgentState:
    """Node to generate final response."""
    return {
        'messages': state['messages'] + [{'role': 'assistant', 'content': state['report']}],
        'location': state['location'],
        'stores': state['stores'],
        'report': state['report']
    }

def build_pipeline():
    """Build and return the LangGraph workflow."""
    # Create the graph
    g = StateGraph(AgentState)
    
    # Add nodes
    g.add_node("search", search_node)
    g.add_node("format", format_node)
    g.add_node("respond", respond_node)
    
    # Define the graph flow
    g.add_edge("search", "format")
    g.add_edge("format", "respond")
    g.add_edge("respond", END)
    
    # Set entry point
    g.set_entry_point("search")
    
    # Compile the graph
    return g.compile()

if __name__ == "__main__":
    # Initialize the language model with API key from .env
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        google_api_key=GEMINI_API_KEY
    )
    
    # Build and compile the graph
    workflow = build_pipeline()
    
    # Get user input
    loc = input("Enter location: ").strip() or "Koramangala, Bangalore"
    
    # Initial state
    state = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant that researches clothing store competitors."},
            {"role": "user", "content": f"Find clothing store competitors near {loc}"}
        ],
        "location": loc,
        "stores": [],
        "report": ""
    }
    
    # Run the workflow
    for output in workflow.stream(state):
        state = output
        if "__end__" in output:
            break

    # Extract final node output
    final_state = state.get("respond", {})

    print("\nCompetitor Analysis Complete!")
    print("-" * 50)
    print(final_state.get("report", "No report generated."))


