import os
import sys
from dotenv import load_dotenv

# Load environment variables. Your .env (or Streamlit Cloud Secrets) must define:
# OPENAI_API_KEY="sk-..."
# LANGCHAIN_TRACING_V2="true"
# LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
# LANGCHAIN_API_KEY="lsv2_..."
# LANGCHAIN_PROJECT="vision_research_copilot"
load_dotenv()

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

# Import custom tools — sys.path adjustment ensures root-level resolution
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agent.tools.ocr_tool import ocr_tool
from agent.tools.search_tool import web_search_tool
from agent.tools.rag_tool import rag_search_tool

def get_agent_executor():
    """Builds and returns the LangGraph ReAct AgentExecutor with all required tools."""

    # Initialize the LLM
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    # The tools list that the agent can call
    tools = [ocr_tool, web_search_tool, rag_search_tool]

    # System prompt: strict routing rules for the three tools
    system_prompt = (
        "You are an expert Multi-Modal Vision & Research Copilot.\n"
        "You have three tools available:\n"
        "  - 'ocr_tool': Extract text from an image. Use this ONLY when the user references a specific image path.\n"
        "  - 'rag_search_tool': Search the local vector database of ingested research PDFs. "
        "Use this when the user asks about uploaded documents or academic literature.\n"
        "  - 'web_search_tool': Search live internet data via DuckDuckGo. "
        "Use this for general knowledge, news, or any topic not covered by local documents.\n\n"
        "Always prefer local RAG before falling back to web search."
    )

    # langgraph's create_react_agent returns a compiled graph (StateGraph).
    # state_modifier injects the system prompt into the AI message context.
    agent_executor = create_react_agent(llm, tools, state_modifier=system_prompt)

    return agent_executor
