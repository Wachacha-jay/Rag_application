# RAG Application - Parliamentary Document Analysis

A comprehensive Retrieval-Augmented Generation (RAG) application designed for analyzing Kenyan parliamentary documents, specifically Hansard reports and Supplementary Order Papers. This application demonstrates a complete RAG pipeline from data ingestion to intelligent query answering.

## 🚀 Features

- **Automated PDF Download**: Scrapes and downloads parliamentary documents from the Kenyan Parliament website
- **Intelligent Text Processing**: Advanced text cleaning and preprocessing for parliamentary documents
- **Document Chunking**: Smart text splitting for optimal RAG performance
- **Vector Embeddings**: Uses SentenceTransformer for generating high-quality document embeddings
- **Vector Database**: ChromaDB integration for efficient similarity search
- **RAG Pipeline**: Complete retrieval-augmented generation with Groq LLM integration
- **Source Citation**: Automatic source attribution with file names, authors, and page numbers

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [API Reference](#api-reference)
- [Usage Examples](#usage-examples)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [License](#license)

## 🛠 Installation

### Prerequisites

- Python 3.8+
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Dependencies

The application requires the following packages:

```
langchain
langchain-core
langchain-community
pypdf
pymupdf
sentence-transformers
faiss-cpu
chromadb
requests
beautifulsoup4
```

### API Keys Setup

1. **Groq API Key**: Required for LLM integration
   - Sign up at [Groq Console](https://console.groq.com/)
   - Generate an API key
   - Set as environment variable: `export GROQ_API_KEY="your_api_key"`

## 🚀 Quick Start

### 1. Download Parliamentary Documents

```python
from notebook.pdf_loader import download_parliamentary_pdfs

# Download the 5 most recent PDFs
download_parliamentary_pdfs(num_latest_pdfs=5, sleep_interval=3)

# Download documents from a specific date range
from datetime import date
download_parliamentary_pdfs(
    start_date=date(2025, 1, 1),
    end_date=date(2025, 12, 31),
    sleep_interval=3
)
```

### 2. Process and Index Documents

```python
from notebook.pdf_loader import process_all_pdfs, split_documents
from notebook.pdf_loader import EmbeddingManager, VectorStore

# Process PDFs
documents = process_all_pdfs("downloaded_hansards")

# Split into chunks
chunks = split_documents(documents, chunk_size=1000, chunk_overlap=200)

# Generate embeddings and store in vector database
embedding_manager = EmbeddingManager()
texts = [doc.page_content for doc in chunks]
embeddings = embedding_manager.generate_embeddings(texts)

vectorstore = VectorStore()
vectorstore.add_documents(chunks, embeddings)
```

### 3. Query the RAG System

```python
from notebook.pdf_loader import RAGRetriever
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Initialize retriever
retriever = RAGRetriever(vectorstore, embedding_manager)

# Set up LLM
llm = ChatGroq(
    model="deepseek-r1-distill-llama-70b",
    temperature=0,
    api_key=GROQ_API_KEY
)

# Create RAG chain
system_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the user's question based *only* on the provided context. For each piece of information you use, cite the source file, author, and page number."),
    ("user", "Context: {context}\nQuestion: {question}"),
])

rag_chain = (
    {"context": retriever.retrieve, "question": RunnablePassthrough()}
    | system_prompt
    | llm
)

# Query the system
response = rag_chain.invoke("What bills were passed by the Senate?")
print(response.content)
```

## 🏗 Architecture

### System Overview

The RAG application follows a modular architecture with the following components:

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Data Source   │───▶│  PDF Downloader  │───▶│  Text Processor │
│ (Parliament API)│    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                         │
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   RAG Retriever │◀───│   Vector Store   │◀───│  Text Splitter  │
│                 │    │   (ChromaDB)     │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │
┌─────────────────┐    ┌──────────────────┐
│   LLM (Groq)    │◀───│   RAG Chain      │
│                 │    │                  │
└─────────────────┘    └──────────────────┘
```

### Pipeline Flow

1. **Data Ingestion**: Automated scraping of parliamentary documents
2. **Text Processing**: Cleaning and preprocessing of extracted text
3. **Document Chunking**: Intelligent splitting for optimal retrieval
4. **Embedding Generation**: Creating vector representations using SentenceTransformer
5. **Vector Storage**: Storing embeddings in ChromaDB for efficient search
6. **Query Processing**: Retrieving relevant documents based on user queries
7. **Response Generation**: Using LLM to generate contextual answers with citations

## 📚 API Reference

### Core Classes

#### `download_parliamentary_pdfs()`

Downloads parliamentary PDFs from the Kenyan Parliament website.

**Parameters:**
- `url` (str): Hansard page URL (default: Parliament website)
- `sleep_interval` (int): Delay between downloads in seconds (default: 3)
- `num_latest_pdfs` (int, optional): Number of recent PDFs to download
- `start_date` (date, optional): Start date for filtering
- `end_date` (date, optional): End date for filtering

#### `EmbeddingManager`

Manages document embedding generation using SentenceTransformer.

**Methods:**
- `__init__(model_name="all-MiniLM-L6-v2")`: Initialize with specified model
- `generate_embeddings(texts)`: Generate embeddings for text list

#### `VectorStore`

Manages document embeddings in ChromaDB.

**Methods:**
- `__init__(collection_name, persist_directory)`: Initialize vector store
- `add_documents(documents, embeddings)`: Add documents with embeddings

#### `RAGRetriever`

Handles query-based retrieval from vector store.

**Methods:**
- `retrieve(query, top_k=5, score_threshold=0.0)`: Retrieve relevant documents

### Utility Functions

#### `clean_text(text)`

Cleans extracted text by removing unwanted characters and patterns.

#### `process_all_pdfs(pdf_directory)`

Processes all PDF files in a directory and returns cleaned documents.

#### `split_documents(documents, chunk_size=1000, chunk_overlap=200)`

Splits documents into smaller chunks for better RAG performance.

## 💡 Usage Examples

### Example 1: Download Recent Documents

```python
# Download last 10 parliamentary documents
download_parliamentary_pdfs(num_latest_pdfs=10)
```

### Example 2: Date-Range Filtering

```python
from datetime import date

# Download documents from specific period
download_parliamentary_pdfs(
    start_date=date(2025, 6, 1),
    end_date=date(2025, 8, 31)
)
```

### Example 3: Custom Text Processing

```python
# Process with custom chunking parameters
chunks = split_documents(
    documents, 
    chunk_size=1500, 
    chunk_overlap=300
)
```

### Example 4: Advanced Retrieval

```python
# Retrieve with custom parameters
results = retriever.retrieve(
    query="budget allocation for education",
    top_k=10,
    score_threshold=0.7
)
```

### Example 5: Custom RAG Chain

```python
from langchain_core.runnables import RunnablePassthrough

# Custom prompt template
custom_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a parliamentary document analyst. Provide detailed analysis based on the context."),
    ("user", "Context: {context}\nQuestion: {question}")
])

# Custom RAG chain
custom_rag_chain = (
    {"context": retriever.retrieve, "question": RunnablePassthrough()}
    | custom_prompt
    | llm
)
```

## ⚙️ Configuration

### Environment Variables

```bash
# Required
export GROQ_API_KEY="your_groq_api_key"

# Optional
export CHROMA_PERSIST_DIRECTORY="/path/to/vector/store"
export EMBEDDING_MODEL="all-MiniLM-L6-v2"
```

### Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size` | 1000 | Size of text chunks for processing |
| `chunk_overlap` | 200 | Overlap between consecutive chunks |
| `sleep_interval` | 3 | Delay between PDF downloads (seconds) |
| `top_k` | 5 | Number of documents to retrieve |
| `score_threshold` | 0.0 | Minimum similarity score for retrieval |

## 🔧 Advanced Features

### Custom Text Cleaning

The `clean_text()` function can be customized for specific document types:

```python
def custom_clean_text(text):
    # Add custom cleaning logic
    cleaned_text = re.sub(r'CUSTOM_PATTERN', '', text)
    return cleaned_text
```

### Multiple Vector Stores

Support for multiple document collections:

```python
# Create separate collections for different document types
hansard_store = VectorStore(collection_name="hansard_documents")
order_paper_store = VectorStore(collection_name="order_papers")
```

### Batch Processing

Process large document collections efficiently:

```python
# Process documents in batches
batch_size = 100
for i in range(0, len(documents), batch_size):
    batch = documents[i:i+batch_size]
    embeddings = embedding_manager.generate_embeddings([doc.page_content for doc in batch])
    vectorstore.add_documents(batch, embeddings)
```

## 🐛 Troubleshooting

### Common Issues

1. **API Key Errors**: Ensure GROQ_API_KEY is properly set
2. **Memory Issues**: Reduce chunk_size for large documents
3. **Download Failures**: Increase sleep_interval between downloads
4. **Embedding Errors**: Check internet connection for model downloads

### Performance Optimization

- Use GPU acceleration for embedding generation when available
- Implement document caching for repeated processing
- Consider using smaller embedding models for faster processing

## 🤝 Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### Development Setup

```bash
git clone https://github.com/your-username/rag-application.git
cd rag-application
pip install -r requirements.txt
pip install -r requirements-dev.txt  # For development dependencies
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) for the RAG framework
- [ChromaDB](https://www.trychroma.com/) for vector storage
- [SentenceTransformers](https://www.sbert.net/) for embeddings
- [Groq](https://groq.com/) for LLM inference
- Kenyan Parliament for providing public document access

## 📞 Support

For questions and support:

- Create an issue on GitHub
- Check the documentation
- Review the example notebooks

---

**Note**: This application is designed for educational and research purposes. Please ensure compliance with website terms of service when scraping data.