import os
import sys
from dotenv import load_dotenv

# Load environment variables (e.g., OPENAI_API_KEY, and LangSmith configurations)
# Make sure .env defines:
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
# LANGCHAIN_API_KEY="..."
# LANGCHAIN_PROJECT="vision_research_copilot"
# OPENAI_API_KEY="..."
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate

# Import custom tools
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agent.tools.ocr_tool import ocr_tool
from agent.tools.search_tool import web_search_tool
from agent.tools.rag_tool import rag_search_tool

def get_agent_executor():
    """Builds and returns the LangChain AgentExecutor with all required tools."""
    # Initialize the LLM (Using OpenAI's GPT-4o as default)
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    # Compile the tools list
    tools = [ocr_tool, web_search_tool, rag_search_tool]

    # Create a strict system prompt instructing the agent on tool usage
    system_prompt = """You are an expert Multi-Modal Vision & Research Copilot.
You have access to the following tools:

{tools}

Follow these strict rules when deciding which tool to use:
1. If the user asks about a provided image or provides an image file path, you must use the 'ocr_tool' to extract text from it.
2. If the user asks about local literature, uploaded papers, or stored documents, use the 'rag_search_tool' to search the vector database.
3. If the user asks for up-to-date information, news, or general knowledge not currently in the local database, use the 'web_search_tool'.

Use the following format to reason and act:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Question: {input}
Thought: {agent_scratchpad}
"""

    prompt = PromptTemplate.from_template(system_prompt)
    
    # Initialize ReAct agent
    agent = create_react_agent(llm, tools, prompt)
    
    # Create AgentExecutor
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True, 
        handle_parsing_errors=True
    )
    return agent_executor
