# 🇺🇦 UA Legal RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system for Ukrainian legislation.
This system answers questions based on the Criminal Code, Civil Code, etc., providing citations for every answer.

## Features
- **Hybrid Search**: Combines BM25 (keyword) and SBERT (semantic) search for high recall.
- **Reranking**: Uses `cross-encoder/ms-marco-MiniLM-L-12-v2` to re-rank top results for high precision.
- **LLM**: Powered by **Llama 3.1 70B** (via Groq) for accurate, Ukrainian-language answers.
- **Citations**: Automatically cites legal sources (e.g., `[1] ККУ, ст. 187`).

## Installation

1. **Install Python 3.9+** and dependencies:
   ```bash
   uv pip install -r requirements.txt
   ```
   *(Or just `pip install -r requirements.txt`)*

2. **Data Preparation**:
   Ensure `parsed_chunks.json` and `embeddings.pt` are in the project root.
   If not, run `parser.py` first.

## Running the App

```bash
python app.py
```
The interface will be available at `http://localhost:7860`.

## Configuration
- Open `config.py` to change models or default parameters.
- You will need a **Groq API Key** to generate answers. Get one at [console.groq.com](https://console.groq.com).

## Project Structure
```
project/
├── app.py                 # Gradio UI entry point
├── config.py              # Configuration
├── requirements.txt       # Dependencies
├── modules/
│   ├── rag_system.py      # Orchestrator
│   ├── retriever.py       # Hybrid Search
│   ├── reranker.py        # Cross-Encoder
│   └── llm_handler.py     # LiteLLM Integration
```

## Example Queries
1. **Keyword-specific**: `стаття 187 ч 1` (Will cite Art. 187 directly)
2. **Concept-based**: `Як звільнити працівника за прогул` (Will find relevant Labor Code articles)
3. **Complex**: `Яка різниця між крадіжкою і грабежем?`
