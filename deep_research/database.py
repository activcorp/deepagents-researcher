import sqlite3
import os
import chromadb
from chromadb.config import Settings

DB_PATH = "research.db"
CHROMA_PATH = "./chroma_db"

def setup_sqlite():
    """Sets up the SQLite database for audit logging."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sources (
            pmid TEXT PRIMARY KEY,
            title TEXT,
            filename TEXT,
            verified BOOLEAN DEFAULT 0,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def get_chroma_client():
    """Returns a persistent ChromaDB client."""
    # Ensure the directory exists
    if not os.path.exists(CHROMA_PATH):
        os.makedirs(CHROMA_PATH)

    return chromadb.PersistentClient(path=CHROMA_PATH)

def log_source_to_sqlite(pmid, title, filename):
    """Logs a research source to the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT OR REPLACE INTO sources (pmid, title, filename, verified) VALUES (?, ?, ?, 1)",
            (pmid, title, filename)
        )
        conn.commit()
    except Exception as e:
        print(f"Error logging to SQLite: {e}")
    finally:
        conn.close()

def add_to_vectorstore(text, metadata):
    """Adds a text chunk with metadata to ChromaDB."""
    client = get_chroma_client()
    collection = client.get_or_create_collection(name="research_evidence")

    # We use the PMID and a hash or simple index as the ID
    import hashlib
    chunk_id = hashlib.md5(text.encode()).hexdigest()

    # Use upsert to handle duplicates gracefully
    collection.upsert(
        documents=[text],
        metadatas=[metadata],
        ids=[chunk_id]
    )
