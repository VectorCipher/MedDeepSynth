"""
Backup configuration file
"""

from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    APP_NAME: str = "MedDeepSynth"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:7b"
    MAX_FILE_SIZE: int = 52428800
    
    class Config:
        env_file = ".env"

settings = Settings()