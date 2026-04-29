# LLM-Powered Document Query System

A production-grade intelligent document query-retrieval system built for hackathon competitions. This system processes documents (PDF, DOCX, EML) from URLs, performs semantic search using FAISS, and generates accurate answers using LLM APIs.

## 🚀 Features

- **Multi-format Document Support**: PDF, DOCX, and EML files (including Azure Blob URLs)
- **Semantic Search**: Uses sentence-transformers with "all-MiniLM-L6-v2" model and FAISS indexing
- **LLM-Powered Answers**: Supports both OpenAI GPT-4 and Groq APIs with fallback
- **Caching System**: Intelligent caching of embeddings and FAISS indices
- **RESTful API**: FastAPI backend with Bearer token authentication
- **Web Interface**: Clean HTML/JS frontend for easy testing
- **Production Ready**: Comprehensive error handling, logging, and optimization

## 📋 Requirements

- Python 3.8+
- At least one API key: OpenAI or Groq
- Internet connection for document downloads and API calls

## 🛠️ Installation & Setup

### 1. Install Dependencies

```bash
# Install required packages
pip install fastapi uvicorn sentence-transformers faiss-cpu torch
pip install PyMuPDF python-docx requests python-dotenv
pip install openai groq python-multipart
