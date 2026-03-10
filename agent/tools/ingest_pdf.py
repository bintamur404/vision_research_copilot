import os
import sys
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from database.sqlite_vector import SQLiteVectorDB

def ingest_pdf(pdf_path: str):
    """
    Reads a PDF, extracts text, chunks it using RecursiveCharacterTextSplitter,
    and inserts the chunks into the SQLite vector database.
    """
    print(f"Reading PDF: {pdf_path}")
    text_content = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text_content += extracted + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return False

    if not text_content.strip():
        print("No text could be extracted from the PDF.")
        return False

    # Initialize the chunker
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len
    )

    chunks = text_splitter.split_text(text_content)
    print(f"Split PDF into {len(chunks)} chunks.")

    # Insert into the database
    db = SQLiteVectorDB()
    for i, chunk in enumerate(chunks):
        db.insert_chunk(chunk, metadata=f'{{"source": "{os.path.basename(pdf_path)}", "chunk": {i}}}')
    print("Ingestion complete.")
    return True

if __name__ == "__main__":
    if len(sys.argv) > 1:
        ingest_pdf(sys.argv[1])
    else:
        print("Please provide a PDF file path to ingest.")
