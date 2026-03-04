import os
from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()

_search = TavilySearch(
    max_results=3,
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)

def search_tool(query: str) -> list:
    """Invoke Tavily and always return a clean list of result dicts."""
    raw = _search.invoke(query)
    if isinstance(raw, dict):
        return raw.get("results", [])
    return raw