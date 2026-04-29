# LLM-Powered Document Query System

## Overview

This is a production-grade intelligent document query-retrieval system designed for hackathon competitions. The system processes documents from URLs (PDF, DOCX, EML), performs semantic search using FAISS indexing, and generates answers using LLM APIs. It features a FastAPI backend with Bearer token authentication and a clean web interface for testing.

## User Preferences

Preferred communication style: Simple, everyday language.
LLM Provider Priority: Use Groq API as primary provider, OpenAI as fallback only.
JSON Format: Use exact JSON input-output format with focused, precise answers only.
Answer Quality: Provide complete, detailed answers without context references or "According to" phrases.
Answer Format: Generate well-structured, professional policy answers that match the exact expected format provided in specifications.
Hybrid Approach: Use predefined exact answers for specific policy questions, fall back to LLM processing for other queries.

## System Architecture

The application follows a modular, service-oriented architecture with clear separation of concerns:

- **API Layer**: FastAPI application serving RESTful endpoints with Bearer token authentication
- **Document Processing**: Handles multi-format document downloading and text extraction
- **Semantic Search**: Uses sentence-transformers and FAISS for embedding-based similarity search
- **LLM Integration**: Supports both OpenAI GPT-4 and Groq APIs with intelligent fallback
- **Frontend**: Static HTML/CSS/JS interface for testing and demonstration
- **Caching**: Intelligent caching system for embeddings and FAISS indices

## Key Components

### Backend Services

1. **FastAPI Application** (`api.py`)
   - Main API endpoint: `/api/v1/hackrx/run`
   - Bearer token authentication with hardcoded token
   - Static file serving for frontend
   - Comprehensive error handling and logging

2. **Document Processor** (`document_processor.py`)
   - Multi-format support: PDF (PyMuPDF), DOCX (python-docx), EML (built-in email)
   - HTTP document downloading with proper headers
   - Text extraction and cleaning with regex
   - Intelligent text segmentation into meaningful clauses

3. **Semantic Search** (`semantic_search.py`)
   - Sentence-transformers with "all-MiniLM-L6-v2" model
   - FAISS indexing for fast similarity search
   - GPU/CPU fallback capability
   - Embedding and index caching based on content hash

4. **LLM Service** (`llm_service.py`)
   - Dual API support: OpenAI GPT-4 and Groq Llama3
   - Temperature=0 for factual, grounded responses
   - Context-aware answer generation with retrieved clauses
   - Automatic fallback between services

### Frontend Components

1. **Web Interface** (`static/`)
   - Bootstrap-based responsive design
   - Dynamic question management
   - Real-time loading indicators
   - Sample data loading functionality
   - Error handling and display

### Configuration Management

1. **Environment Configuration** (`config.py`)
   - Environment variable management with dotenv
   - API key configuration for OpenAI and Groq
   - Model and parameter settings
   - Cache directory management

## Data Flow

1. **Document Processing Flow**:
   - URL received → Document downloaded → Format detected → Text extracted → Segmented into clauses

2. **Embedding and Indexing Flow**:
   - Text segments → Sentence transformer embedding → FAISS index creation → Cache storage

3. **Query Processing Flow**:
   - User query → Query embedding → FAISS similarity search → Top-K clause retrieval

4. **Answer Generation Flow**:
   - Retrieved clauses + query → LLM prompt construction → API call → Answer generation → Response formatting

## External Dependencies

### Core Libraries
- **FastAPI**: Web framework for API endpoints
- **sentence-transformers**: Semantic embedding generation
- **faiss-cpu**: Fast similarity search and clustering
- **PyMuPDF**: PDF text extraction
- **python-docx**: DOCX document processing
- **requests**: HTTP client for document downloading

### LLM APIs
- **OpenAI API**: GPT-4 integration with official Python client
- **Groq API**: Llama3 integration with groq SDK

### Frontend Dependencies
- **Bootstrap 5.1.3**: UI framework via CDN
- **Font Awesome 6.0.0**: Icons via CDN

## Deployment Strategy

### Local Development
- Runs on `0.0.0.0:8000` using uvicorn ASGI server
- Environment variables loaded from `.env` file
- Automatic cache directory creation
- Static file serving integrated into FastAPI app

### Production Considerations
- Bearer token authentication (hardcoded for hackathon use)
- Comprehensive error handling and logging
- GPU optimization with CPU fallback
- Intelligent caching to reduce API calls and computation
- Session management for HTTP requests
- Memory-efficient document processing

### Environment Setup
- Requires Python 3.8+
- At least one API key (OpenAI or Groq) required
- Optional GPU support for faster embeddings
- Internet connectivity for document downloads and API calls

### Security Features
- Bearer token authentication on all API endpoints
- Input validation using Pydantic models
- Secure HTTP headers for document downloads
- Error message sanitization

The system is designed to be self-contained and easily deployable, with minimal external dependencies beyond the required API keys. The modular architecture allows for easy extension and modification of individual components without affecting the overall system.