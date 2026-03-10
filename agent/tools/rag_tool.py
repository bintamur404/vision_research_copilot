import os
import sys
from langchain_core.tools import tool

# Adjusting path to safely import the database layer
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from database.sqlite_vector import SQLiteVectorDB

db = SQLiteVectorDB()

@tool
def rag_search_tool(query: str) -> str:
    """
    Searches the local knowledge base consisting of ingested research papers and documents.
    Use this tool whenever the user asks about academic papers, stored local literature, or previously ingested PDFs.
    Args:
        query: The semantic search query string.
    Returns:
        The top relevant document chunks as a string.
    """
    try:
        # The vector DB uses sqlite-vec and all-MiniLM-L6-v2 embeddings for similarity search
        results = db.similarity_search(query, top_k=3)
        if not results:
            return "No relevant documents found in the local knowledge base."
        
        # Combine the text from the top results into a formatted string
        answer = "\n\n---\n\n".join([f"Document Snippet (Distance: {dist:.4f}):\n{text}" for text, dist in results])
        return answer
    except Exception as e:
        return f"Error querying local vector database: {str(e)}"
