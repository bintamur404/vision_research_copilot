import os
import sys
import tempfile
import streamlit as st

# Adjust path to import agent modules safely
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agent.orchestrator import get_agent_executor
from agent.tools.ingest_pdf import ingest_pdf

# Set page config for wide layout and dark mode styling internally done by default Streamlit theme
st.set_page_config(page_title="Multi-Modal Vision & Research Copilot", layout="wide", page_icon="🔬")

# Initialize the agent executor
@st.cache_resource
def load_agent():
    return get_agent_executor()

agent_executor = load_agent()

# Sidebar: File Uploaders
st.sidebar.title("Data Sources")
st.sidebar.markdown("Upload PDFs to build the local knowledge base or images for the OCR context in the current chat.")

pdf_file = st.sidebar.file_uploader("Upload local research papers (PDF)", type=["pdf"])
image_file = st.sidebar.file_uploader("Upload an Image for OCR", type=["png", "jpg", "jpeg"])

if st.sidebar.button("Process Documents"):
    if pdf_file:
        with st.spinner("Ingesting PDF into SQLite Vector DB..."):
            # Save temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_file.getvalue())
                tmp_path = tmp.name
            success = ingest_pdf(tmp_path)
            if success:
                st.sidebar.success("PDF ingested successfully!")
            else:
                st.sidebar.error("Failed to ingest PDF.")
    else:
        st.sidebar.warning("Please upload a PDF first.")

active_image_path = None
if image_file:
    # Save the image to a known temporary location so the agent can read it
    with open("temp_image.png", "wb") as f:
        f.write(image_file.getvalue())
    active_image_path = os.path.abspath("temp_image.png")
    st.sidebar.success("Image buffered for current conversation. You can now ask questions about it.")
    st.sidebar.image(image_file, caption="Buffered Image Context", use_container_width=True)


# Main Interface
st.title("Multi-Modal Vision & Research Copilot")
st.markdown("Ask questions about your data. The agent will route queries to the OCR tool, Vector Database, or DuckDuckGo.")

# Maintain chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

user_query = st.chat_input("Enter your prompt...")

if user_query:
    # Render user query
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    # Inject image path if active
    full_prompt = user_query
    if active_image_path:
        full_prompt += f"\n\n[Context: The user has uploaded an image available at this absolute path: '{active_image_path}'. Use the ocr_tool if the user query references the image.]"

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = agent_executor.invoke({"input": full_prompt})
                final_answer = response.get("output", "I could not find an answer.")
                st.write(final_answer)
                st.session_state.messages.append({"role": "assistant", "content": final_answer})
            except Exception as e:
                st.error(f"Error communicating with agent: {str(e)}")
