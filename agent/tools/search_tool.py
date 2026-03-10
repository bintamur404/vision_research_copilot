from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.tools import tool

# Initialize the DuckDuckGo search tool
# This searches live internet data and returns snippets, which is useful for latest news and papers
ddg_search = DuckDuckGoSearchResults()

@tool
def web_search_tool(query: str) -> str:
    """
    Searches the live internet using DuckDuckGo.
    Use this tool when you need up-to-date information, news, or general knowledge not contained in the provided documents.
    Args:
        query: The search query string.
    Returns:
        The search results as a string.
    """
    try:
        results = ddg_search.invoke(query)
        return results if results else "No results found."
    except Exception as e:
        return f"Error executing web search: {str(e)}"
