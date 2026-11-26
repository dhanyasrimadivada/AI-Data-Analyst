"""
Configuration module for AI Data Analyst.
Handles environment variables, paths, and system settings safely.
"""

import os
from pathlib import Path

from dotenv import load_dotenv, find_dotenv


# ---------------------------------------------------------
# Load .env
# ---------------------------------------------------------

load_dotenv(find_dotenv(usecwd=True))


# ---------------------------------------------------------
# Base Directory & Paths
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# SQLite Database
# ---------------------------------------------------------

DEFAULT_DB_PATH = DATA_DIR / "data_analyst.db"

SQLITE_DB_PATH = Path(
    os.getenv(
        "SQLITE_DB_PATH",
        str(DEFAULT_DB_PATH)
    )
)

# ---------------------------------------------------------
# Groq Configuration
# ---------------------------------------------------------

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    ""
).strip()


# IMPORTANT:
# This is a model that you already verified
# is available with your Groq API key.

DEFAULT_GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
).strip()


# Models actually available from your Groq account
# based on the model list you checked earlier.

AVAILABLE_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.6-27b",
    "qwen/qwen3.8-27b",
]


# ---------------------------------------------------------
# API Key Validation
# ---------------------------------------------------------

def is_groq_api_key_valid(
    api_key: str = None
) -> bool:

    key = (
        api_key or GROQ_API_KEY
    ).strip()

    return bool(
        key
        and key != "your_groq_api_key_here"
        and len(key) > 10
    )