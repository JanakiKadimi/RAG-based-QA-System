"""
Main entry point for the LLM-powered intelligent document query-retrieval system.
Runs the FastAPI server with all endpoints and static file serving.
"""
import uvicorn
from api import app

if __name__ == "__main__":
    # Run the FastAPI application
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
