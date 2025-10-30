# """
# Configuration management using Pydantic.
# Loads environment variables from the .env file.
# """

# import logging
# from pydantic_settings import BaseSettings, SettingsConfigDict

# # Set up a basic logger for the config module
# logger = logging.getLogger(__name__)

# class Settings(BaseSettings):
#     """
#     Holds all application settings, loaded from environment variables.
#     """
#     # Load settings from a .env file
#     model_config = SettingsConfigDict(
#         env_file=".env",
#         env_file_encoding="utf-8",
#         extra="ignore"
#     )

#     GOOGLE_API_KEY: str

#     # LLM Configuration
#     LLM_MODEL_NAME: str = "gemini-1.5-flash"
#     EMBEDDING_MODEL_NAME: str = "models/embedding-001"
#     LLM_TEMPERATURE: float = 0.0
#     LLM_MAX_RETRIES: int = 3

#     # Data Processing Configuration
#     CHUNK_SIZE: int = 1000
#     CHUNK_OVERLAP: int = 100

#     # Output Configuration
#     RESULTS_DIR: str = "results"
#     RESULTS_FILENAME_PREFIX: str = "rag_comparison"

# # Create a single instance to be imported by other modules
# try:
#     settings = Settings()
# except Exception as e:
#     logger.critical(f"Failed to load settings. Ensure .env file exists and GOOGLE_API_KEY is set. Error: {e}")
#     # Exit or raise, as the application cannot run without settings
#     raise

"""
Configuration management using Pydantic.
Loads environment variables from the .env file.
"""

import logging
from pydantic_settings import BaseSettings, SettingsConfigDict

# Set up a basic logger for the config module
logger = logging.getLogger(__name__)

class Settings(BaseSettings):
    """
    Holds all application settings, loaded from environment variables.
    """
    # Load settings from a .env file
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    GOOGLE_API_KEY: str

    # LLM Configuration
    LLM_MODEL_NAME: str = "gemini-2.5-flash"  # ✅ Fixed model name
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_RETRIES: int = 3

    # Embedding Configuration (now using HuggingFace instead of Google)
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"  # ✅ Updated
    
    # Data Processing Configuration
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 100

    # Output Configuration
    RESULTS_DIR: str = "results"
    RESULTS_FILENAME_PREFIX: str = "rag_comparison"

# Create a single instance to be imported by other modules
try:
    settings = Settings()
except Exception as e:
    logger.critical(f"Failed to load settings. Ensure .env file exists and GOOGLE_API_KEY is set. Error: {e}")
    # Exit or raise, as the application cannot run without settings
    raise
