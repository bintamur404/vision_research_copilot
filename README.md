# Multi-Modal Vision & Research Copilot 🔬

An advanced, production-ready AI Copilot that combines RAG (Retrieval-Augmented Generation), OCR, and Live Web Search. Built using an entirely local SQLite Vector database via `sqlite-vec`.

## Features
- **Local SQLite Vector Database** powered by `sqlite-vec` (No Chroma, No Pinecone)
- **Multi-Modal Capabilities**: OCR images using Tesseract
- **Research RAG Engine**: Upload and chunk academic PDFs internally utilizing LangChain's pipeline
- **Web Search**: DuckDuckGo fallback for live internet data

## Installation
1. Install Python dependencies:
```bash
pip install -r requirements.txt
```
2. Make sure you install the `tesseract-ocr` binaries on your system (Required for PyTesseract).
3. Create a `.env` file at the root exactly mapping the required variables:
```
OPENAI_API_KEY=sk-...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=lsv2_...
LANGCHAIN_PROJECT=vision_research_copilot
```

## Running the App
Run streamlit from the project root:
```bash
streamlit run app/ui.py
```

## Deployment on Streamlit Community Cloud
1. Push this folder perfectly structured to a GitHub repository. **Make sure your `.env` file is NOT committed.**
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and create a "New App". Select your Repo.
3. Keep the file path as `app/ui.py`.
4. Enter your secrets into the "Advanced Settings -> Secrets" exactly as they are in your `.env`.
5. Deploy the application.

### LangSmith Tracing
Run several complex queries (e.g., uploading an image and referencing literature alongside the image). 
When done, find the most complex executed trace on your LangSmith dashboard, click "Share", and post the link here:

**Sample LangSmith Trace**: [Insert your trace link here]
