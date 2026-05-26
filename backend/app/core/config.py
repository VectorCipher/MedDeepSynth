"""
Application configuration using Pydantic Settings
"""

from pydantic_settings import BaseSettings
from typing import List, Dict, Any
import os

class Settings(BaseSettings):
    """Application settings"""
    
    # FastAPI Settings
    APP_NAME: str = "MedDeepSynth"
    APP_VERSION: str = "1.0.0"
    FASTAPI_ENV: str = "development"
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    RELOAD: bool = True
    
    # Ollama Configuration
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:9b"
    OLLAMA_TIMEOUT: int = 300
    
    # File Upload
    MAX_FILE_SIZE: int = 52428800  # 50MB
    UPLOAD_FOLDER: str = "backend/uploads/temp"
    PROCESSED_FOLDER: str = "backend/uploads/processed"
    ALLOWED_EXTENSIONS: str = "dcm,jpg,jpeg,png,nii,nii.gz"
    
    # Session
    SESSION_TIMEOUT: int = 3600  # 1 hour
    CLEANUP_INTERVAL: int = 1800  # 30 minutes
    
    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:8080",
        "http://127.0.0.1:*",
    ]
    
    # Database
    DATABASE_URL: str = "sqlite:///./test.db"
    
    # Security
    API_KEY_SECRET: str = "your-secret-key-here"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
    
    @property
    def allowed_extensions_list(self) -> List[str]:
        """Get allowed extensions as list"""
        return [ext.strip() for ext in self.ALLOWED_EXTENSIONS.split(",")]
    
    @property
    def DISEASE_TYPES(self) -> Dict[str, Dict[str, str]]:
        """Get disease types mapping"""
        return {
            'adenocarcinoma_rul': {
                'name': 'Adenocarcinoma – Right Upper Lobe',
                'code': 'ADC_RUL',
                'category': 'lung_cancer'
            },
            'squamous_cell_hilum': {
                'name': 'Squamous Cell Carcinoma – Left Hilum',
                'code': 'SCC_LH',
                'category': 'lung_cancer'
            },
            'metastatic_bilateral': {
                'name': 'Metastatic Lung Disease – Bilateral Nodules',
                'code': 'MLD_BIL',
                'category': 'metastatic'
            }
        }
    
    def create_directories(self):
        """Create necessary directories"""
        os.makedirs(self.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(self.PROCESSED_FOLDER, exist_ok=True)

# Global settings instance
settings = Settings()