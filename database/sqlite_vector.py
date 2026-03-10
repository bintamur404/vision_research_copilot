import sqlite3
import sqlite_vec
import struct
from typing import List, Tuple
from langchain_community.embeddings import HuggingFaceEmbeddings

class SQLiteVectorDB:
    def __init__(self, db_path: str = "vector_store.db"):
        self.db_path = db_path
        # Initialize embeddings with a small, fast model
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_dim = 384  # Dimension for all-MiniLM-L6-v2
        self.init_db()

    def get_connection(self):
        # We must enable sqlite-vec on each connection
        conn = sqlite3.connect(self.db_path)
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return conn

    def init_db(self):
        """Initializes the database schema."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Create a virtual table for vectors
        # vec0 is the sqlite-vec extension's module name.
        cursor.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_items USING vec0(embedding float[{self.vector_dim}])")
        
        # Create a standard table for document metadata and text content
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                metadata TEXT
            )
        ''')
        conn.commit()
        conn.close()

    def serialize_float32(self, vector: List[float]) -> bytes:
        """Serializes a list of floats into a tightly-packed bytes object."""
        return struct.pack(f"{len(vector)}f", *vector)

    def embed_text(self, text: str) -> List[float]:
        """Embeds text using HuggingFaceEmbeddings."""
        return self.embeddings.embed_query(text)

    def insert_chunk(self, text: str, metadata: str = "{}"):
        """Inserts a text chunk and its embedding into the database."""
        # 1. Generate text embedding
        embedding = self.embed_text(text)
        embedding_bytes = self.serialize_float32(embedding)
        
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # 2. Insert into the documents table first to get the row ID
        cursor.execute("INSERT INTO documents (text, metadata) VALUES (?, ?)", (text, metadata))
        doc_id = cursor.lastrowid
        
        # 3. Insert into the vec_items table with the same row ID
        # sqlite-vec uses the 'rowid' implicitly
        cursor.execute("INSERT INTO vec_items (rowid, embedding) VALUES (?, ?)", (doc_id, embedding_bytes))
        
        conn.commit()
        conn.close()
        return doc_id

    def similarity_search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Performs a similarity search using the sqlite-vec extension."""
        query_embedding = self.embed_text(query)
        query_bytes = self.serialize_float32(query_embedding)
        
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # sqlite-vec handles the KNN search syntax matching the embedding mapping.
        cursor.execute(f"""
            SELECT 
                documents.text, 
                vec_items.distance
            FROM vec_items 
            JOIN documents ON vec_items.rowid = documents.id
            WHERE vec_items.embedding MATCH ? AND k = ?
            ORDER BY vec_items.distance ASC
        """, (query_bytes, top_k))
        
        results = cursor.fetchall()
        conn.close()
        return results
