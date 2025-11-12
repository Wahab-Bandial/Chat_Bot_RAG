# config.py
from dotenv import load_dotenv
import os

# Load variables from .env
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
REDIS_URL = os.getenv("REDIS_URL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")
INDEX_NAME = os.getenv("INDEX_NAME")
