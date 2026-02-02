# RAG Assessment

This project implements a Retrieval-Augmented Generation (RAG) pipeline for information retrieval and question answering. It includes scripts for data ingestion, model listing, debugging, and serving a web interface.

## Project Structure

- `debug_rag.py`: Debugging utilities for the RAG pipeline.
- `index.html`: Web interface for interacting with the RAG system.
- `ingest.py`: Script for ingesting and processing data into the retrieval system.
- `list_models.py`: Lists available models for retrieval and generation.
- `product_info.txt`: Contains product information used in the RAG pipeline.
- `rag_chain.py`: Core logic for the RAG chain (retrieval and generation).
- `requirements.txt`: Python dependencies for the project.
- `server.py`: Runs a web server to serve the RAG interface and API.

## Getting Started

### Prerequisites
- Python 3.8+
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### Usage
- **Ingest Data:**
  ```bash
  python ingest.py
  ```
- **List Models:**
  ```bash
  python list_models.py
  ```
- **Run Server:**
  ```bash
  python server.py
  ```
- **Debug RAG:**
  ```bash
  python debug_rag.py
  ```

### Web Interface
Open `index.html` in your browser or access the server endpoint as described in `server.py`.

## License
Specify your license here (e.g., MIT, Apache 2.0).

## Author
Add your name or organization here.
