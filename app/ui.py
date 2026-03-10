import os
import sys
import tempfile
import streamlit as st

# Adjust path for clean root-level module resolution
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agent.orchestrator import get_agent_executor
from agent.tools.ingest_pdf import ingest_pdf

st.set_page_config(
    page_title="Multi-Modal Vision & Research Copilot",
    layout="wide",
    page_icon="🔬"
)

# Cache the agent so it only loads once per session
@st.cache_resource
def load_agent():
    return get_agent_executor()

agent_executor = load_agent()

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("📂 Data Sources")
st.sidebar.markdown("Upload PDFs to build the local knowledge base, or upload images to use in the chat.")

pdf_file  = st.sidebar.file_uploader("Upload Research Papers (PDF)", type=["pdf"])
image_file = st.sidebar.file_uploader("Upload Image for OCR",         type=["png", "jpg", "jpeg"])

if st.sidebar.button("⚙️ Process Documents"):
    if pdf_file:
        with st.spinner("Ingesting PDF into SQLite Vector DB..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_file.getvalue())
                tmp_path = tmp.name
            success = ingest_pdf(tmp_path)
            st.sidebar.success("✅ PDF ingested!") if success else st.sidebar.error("❌ Ingestion failed.")
    else:
        st.sidebar.warning("Please upload a PDF first.")

# Buffer the image so the agent can read it from a stable path
active_image_path = None
if image_file:
    img_path = os.path.join(tempfile.gettempdir(), "copilot_active_image.png")
    with open(img_path, "wb") as f:
        f.write(image_file.getvalue())
    active_image_path = img_path
    st.sidebar.success("🖼️ Image ready. Ask me anything about it!")
    st.sidebar.image(image_file, caption="Active Image Context", use_container_width=True)

# ── Main Chat Interface ────────────────────────────────────────────────────────
st.title("🔬 Multi-Modal Vision & Research Copilot")
st.markdown("Ask about uploaded research papers, images, or any topic. The AI will route to the right tool automatically.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

user_query = st.chat_input("Ask a question...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    # Inject image path context if an image is active
    full_prompt = user_query
    if active_image_path:
        full_prompt += (
            f"\n\n[System Context: The user has uploaded an image."
            f" Its file path is: '{active_image_path}'."
            " If the user is asking about the image, call ocr_tool with this path.]"
        )

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # langgraph agents use a messages-based format
                result = agent_executor.invoke({"messages": [("human", full_prompt)]})
                # Extract the final AI message from the returned state
                final_answer = result["messages"][-1].content
                st.write(final_answer)
                st.session_state.messages.append({"role": "assistant", "content": final_answer})
            except Exception as e:
                st.error(f"Agent error: {e}")
