# from langchain.document_loaders import DirectoryLoader
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
# from langchain.embeddings import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os
import shutil
import csv

# Load environment variables. Assumes that project contains .env file with API keys
load_dotenv()
# Note: Using local HuggingFace embeddings - no OpenAI API key needed

CHROMA_PATH = "chroma"
DATA_PATH = "data/Dataset_Banking_chatbot.csv"
# Limit number of chunks persisted for quick tests (can be set by env var MAX_CHUNKS; set to empty string or "0" to persist all)
MAX_CHUNKS_STR = os.environ.get("MAX_CHUNKS", "")
MAX_CHUNKS = int(MAX_CHUNKS_STR) if MAX_CHUNKS_STR else None


def main():
    generate_data_store()


def generate_data_store():
    documents = load_documents()
    chunks = split_text(documents)
    save_to_chroma(chunks)


def load_documents():
    """Load documents from CSV file."""
    documents = []
    # Try different encodings for CSV file
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
    csvfile = None
    for encoding in encodings:
        try:
            csvfile = open(DATA_PATH, 'r', encoding=encoding)
            reader = csv.DictReader(csvfile)
            for row_idx, row in enumerate(reader):
                # Combine Query and Response into a single document
                content = f"Query: {row['Query']}\nResponse: {row['Response']}"
                doc = Document(
                    page_content=content,
                    metadata={"source": DATA_PATH, "row_id": row_idx}
                )
                documents.append(doc)
            csvfile.close()
            print(f"Loaded {len(documents)} Q&A pairs from CSV (encoding: {encoding})")
            break
        except (UnicodeDecodeError, UnicodeError):
            if csvfile:
                csvfile.close()
            continue
    return documents


def split_text(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")

    if len(chunks) > 10:
        document = chunks[10]
        print(document.page_content)
        print(document.metadata)

    return chunks


def save_to_chroma(chunks: list[Document]):
    # Clear out the database first.
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    # Optionally limit how many chunks we persist (useful for testing).
    if MAX_CHUNKS is not None and MAX_CHUNKS > 0:
        original_count = len(chunks)
        chunks = chunks[:MAX_CHUNKS]
        print(f"Limiting chunks for test: saving {len(chunks)} of {original_count} chunks.")

    # Create a new DB from the documents using local embeddings.
    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma.from_documents(
        chunks, embedding_function, persist_directory=CHROMA_PATH
    )
    db.persist()
    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")


if __name__ == "__main__":
    main()
