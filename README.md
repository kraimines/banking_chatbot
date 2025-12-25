# Banking Chatbot

A professional Retrieval-Augmented Generation (RAG) chatbot for banking inquiries, built with LangChain, ChromaDB, and Streamlit.

## Features

- **RAG Architecture**: Combines retrieval from a knowledge base with generative AI for accurate responses.
- **Local Embeddings**: Uses HuggingFace embeddings for privacy and cost-efficiency.
- **Web Interface**: User-friendly chat interface powered by Streamlit.
- **Banking Dataset**: Trained on a comprehensive banking Q&A dataset.

## Setup

1. Clone the repository and navigate to the project directory.
2. Create a virtual environment: `python -m venv .venv`
3. Activate the virtual environment: `.venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Run the database setup: `python db.py`
6. Launch the chatbot: `streamlit run app.py`

## Usage

- Open the Streamlit app in your browser.
- Ask questions about banking services, such as opening accounts, transfers, loans, etc.
- The chatbot will retrieve relevant information and provide accurate answers.

## Project Structure

- `app.py`: Main Streamlit application for the chatbot interface.
- `db.py`: Script to load and embed the banking dataset into ChromaDB.
- `query.py`: Command-line query tool (for testing).
- `embedding.py`: Basic embedding test script.
- `data/`: Directory containing the banking dataset CSV.
- `chroma/`: Directory for the Chroma vector database (generated).

## Dependencies

- langchain
- langchain-huggingface
- chromadb
- transformers
- torch
- streamlit
- python-dotenv
- sentence-transformers

## License

This project is for educational purposes. Ensure compliance with data privacy regulations when deploying.