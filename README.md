# Shop AI Assistant

A small RAG chatbot that answers questions about a shop.

Built with Python, Ollama, ChromaDB, FastAPI and Docker.

## Run locally

    ollama pull llama3.2:3b
    ollama pull nomic-embed-text
    pip install -r requirements.txt
    python rag2.py    # builds the database, then type exit
    python -m uvicorn api:app

Open http://127.0.0.1:8000
