# 7-Method RAG Comparator 🤖🔬

This project provides a complete, working Python application to implement, run, and compare 7 different Retrieval-Augmented Generation (RAG) methods. It is based on common RAG architectures and provides a framework for evaluating their performance side-by-side.

The entire pipeline uses Google Gemini models for both LLM generation and embeddings, and is built using LangChain.

## 🚀 Project Description

The goal of this project is to provide a clean, modular, and extensible framework for benchmarking RAG pipelines. It loads a document from a web URL, processes it into a vector store, and then runs the same query against 7 different RAG chain implementations, tracking their performance and outputs.

## 🛠️ Tech Stack

* **Python 3.9+**
* **LangChain**: Core framework for RAG pipelines.
* **LLM**: Google Gemini (`gemini-1.5-flash`) via `langchain-google-genai`.
* **Embeddings**: Google Gemini (`models/embedding-001`) via `langchain-google-genai`.
* **Vector Database**: `FAISS` (as a high-performance in-memory store).
* **Document Loading**: `WebBaseLoader` (for web pages).
* **Text Splitting**: `RecursiveCharacterTextSplitter`.
* **Configuration**: `pydantic-settings` (for `.env` management).
* **CLI**: `argparse` (built-in).
* **Export**: `pandas` (for CSV), `json`.
* **Progress Bar**: `tqdm`.

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/rag-comparator.git](https://github.com/your-username/rag-comparator.git)
    cd rag-comparator
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your environment variables:**
    * Get your Google API Key from [Google AI Studio](https://aistudio.google.com/app/apikey).
    * Rename `.env.example` to `.env`.
    * Open `.env` and paste your API key:
    ```
    GOOGLE_API_KEY="YOUR_API_KEY_HERE"
    ```

## Usage

The project is run from the command line. You can specify a URL to scrape and a query to ask.

```bash
python cli.py --url "YOUR_DESIRED_URL" --query "Your question here"