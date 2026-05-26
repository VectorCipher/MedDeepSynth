"""
Image processing and handling service
"""

import os
import uuid
from datetime import datetime
from pathlib import Path
from PIL import Image
from typing import Optional, Tuple
from app.core.config import settings
from app.core.logger import get_logger
from app.models.domain import ImageInfo

logger = get_logger(__name__)

class ImageService:
    """Service for image handling and processing"""
    
    @staticmethod
    def get_allowed_extensions() -> list:
        """Get list of allowed file extensions"""
        return settings.allowed_extensions_list
    
    @staticmethod
    def validate_extension(filename: str) -> bool:
        """Validate file extension"""
        if '.' not in filename:
            raise ValueError("File must have an extension")
        
        ext = filename.rsplit('.', 1)[1].lower()
        allowed = ImageService.get_allowed_extensions()
        
        if ext not in allowed:
            allowed_str = ', '.join(allowed)
            raise ValueError(
                f"File type '.{ext}' not allowed. Allowed types: {allowed_str}"
            )
        return True
    
    @staticmethod
    def validate_file_size(file_size: int) -> bool:
        """Validate file size"""
        if file_size > settings.MAX_FILE_SIZE:
            max_mb = settings.MAX_FILE_SIZE / 1024 / 1024
            actual_mb = file_size / 1024 / 1024
            raise ValueError(
                f"File size {actual_mb:.2f}MB exceeds maximum "
                f"allowed size {max_mb:.2f}MB"
            )
        return True
    
    @staticmethod
    def save_uploaded_image(file, disease_type: str) -> str:
        """
        Save uploaded file to temp folder
        
        Args:
            file: FastAPI UploadFile
            disease_type: Disease type for naming
        
        Returns:
            Path to saved file
        """
        try:
            # Generate unique filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_id = str(uuid.uuid4())[:8]
            file_ext = file.filename.rsplit('.', 1)[1].lower()
            filename = f"{disease_type}_{timestamp}_{unique_id}.{file_ext}"
            
            filepath = os.path.join(settings.UPLOAD_FOLDER, filename)
            
            # Read file content and seek back to start for any future reads
            file.file.seek(0)
            file_content = file.file.read()
            
            # Save file
            with open(filepath, 'wb') as f:
                f.write(file_content)
            
            logger.info(f"Image saved: {filepath} ({len(file_content)} bytes)")
            return filepath
        
        except Exception as e:
            logger.error(f"Error saving image: {str(e)}")
            raise
    
    @staticmethod
    def get_image_info(filepath: str) -> ImageInfo:
        """
        Get information about image
        
        Args:
            filepath: Path to image file
        
        Returns:
            ImageInfo object
        """
        try:
            file_size = os.path.getsize(filepath)
            filename = os.path.basename(filepath)
            
            # Try to get image dimensions
            width, height = None, None
            try:
                img = Image.open(filepath)
                width, height = img.size
                logger.debug(f"Image dimensions: {width}x{height}")
            except Exception as e:
                logger.warning(f"Could not get image dimensions: {str(e)}")
            
            image_info = ImageInfo(
                filename=filename,
                filepath=filepath,
                filesize=file_size,
                width=width,
                height=height,
                uploaded_at=datetime.now()
            )
            
            logger.info(f"Image info: {filename} ({file_size} bytes, {width}x{height})")
            return image_info
        
        except Exception as e:
            logger.error(f"Error getting image info: {str(e)}")
            raise
    
    @staticmethod
    def file_exists(filepath: str) -> bool:
        """Check if file exists"""
        return os.path.isfile(filepath)
    
    @staticmethod
    def delete_file(filepath: str) -> bool:
        """Delete file"""
        try:
            if os.path.isfile(filepath):
                os.remove(filepath)
                logger.info(f"Deleted file: {filepath}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error deleting file: {str(e)}")
            return False
    
    @staticmethod
    def cleanup_old_files(days: int = 7):
        """
        Clean up old uploaded files
        
        Args:
            days: Delete files older than this many days
        """
        import time
        
        current_time = time.time()
        cutoff_time = current_time - (days * 86400)
        
        try:
            for folder in [settings.UPLOAD_FOLDER, settings.PROCESSED_FOLDER]:
                if os.path.exists(folder):
                    for filename in os.listdir(folder):
                        filepath = os.path.join(folder, filename)
                        if os.path.isfile(filepath):
                            if os.stat(filepath).st_mtime < cutoff_time:
                                os.remove(filepath)
                                logger.info(f"Cleaned up: {filepath}")
        except Exception as e:
            logger.error(f"Error cleaning up files: {str(e)}")

# Global instance
image_service = ImageService()