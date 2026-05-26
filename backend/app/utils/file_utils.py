"""
File operation utilities
"""

import os
from pathlib import Path
from app.core.logger import get_logger

logger = get_logger(__name__)

class FileUtils:
    """File operation utilities"""
    
    @staticmethod
    def ensure_directories():
        """Ensure all required directories exist"""
        try:
            from app.core.config import settings
            settings.create_directories()
            logger.info("Directory structure verified")
        except Exception as e:
            logger.error(f"Error creating directories: {str(e)}")
    
    @staticmethod
    def get_file_size_mb(filepath: str) -> float:
        """Get file size in MB"""
        try:
            size_bytes = os.path.getsize(filepath)
            return round(size_bytes / 1024 / 1024, 2)
        except Exception as e:
            logger.error(f"Error getting file size: {str(e)}")
            return 0
    
    @staticmethod
    def path_exists(filepath: str) -> bool:
        """Check if path exists"""
        return os.path.exists(filepath)
    
    @staticmethod
    def is_file(filepath: str) -> bool:
        """Check if path is a file"""
        return os.path.isfile(filepath)
    
    @staticmethod
    def is_directory(dirpath: str) -> bool:
        """Check if path is a directory"""
        return os.path.isdir(dirpath)

# Initialize directories on import
FileUtils.ensure_directories()