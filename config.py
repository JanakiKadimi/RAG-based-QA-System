"""
Configuration management for the document query system.
Handles environment variables and API keys.
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Authentication
BEARER_TOKEN = "f072e58e6d9a51de69f3f1d1a0e267f663a545d4c3b4edda40dba2e631f1ee73"

# Model configurations
SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
OPENAI_MODEL = "gpt-4o"  # the newest OpenAI model is "gpt-4o" which was released May 13, 2024. do not change this unless explicitly requested by the user
GROQ_MODEL = "llama3-8b-8192"

# Search parameters
TOP_K_RETRIEVAL = 5
LLM_TEMPERATURE = 0

# Cache settings
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)
