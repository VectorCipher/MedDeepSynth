"""
Input validation utilities
"""

import os
from app.core.config import settings
from app.services.image_service import image_service
from app.core.logger import get_logger

logger = get_logger(__name__)

class ValidationError(Exception):
    """Custom validation error"""
    pass

class FileValidator:
    """File validation utilities"""
    
    @staticmethod
    def validate_file_object(file) -> bool:
        """Validate file object"""
        if not file:
            raise ValidationError("No file provided")
        
        if not hasattr(file, 'filename') or not file.filename:
            raise ValidationError("File has no name")
        
        return True
    
    @staticmethod
    def get_file_size(file) -> int:
        """Get file size in bytes"""
        try:
            # Seek to end to get file size
            current_position = file.file.tell()
            file.file.seek(0, os.SEEK_END)
            file_size = file.file.tell()
            file.file.seek(current_position)  # Seek back to original position
            return file_size
        except Exception as e:
            logger.error(f"Error getting file size: {str(e)}")
            raise ValidationError(f"Could not determine file size: {str(e)}")
    
    @staticmethod
    def validate_uploaded_file(file) -> bool:
        """Complete file validation"""
        try:
            # Check file exists
            FileValidator.validate_file_object(file)
            
            # Validate extension
            image_service.validate_extension(file.filename)
            
            # Validate size using corrected method
            file_size = FileValidator.get_file_size(file)
            image_service.validate_file_size(file_size)
            
            logger.info(f"File validation passed: {file.filename} ({file_size} bytes)")
            return True
        
        except ValidationError:
            raise
        except Exception as e:
            logger.error(f"File validation error: {str(e)}")
            raise ValidationError(str(e))

class DiseaseValidator:
    """Disease type validation"""
    
    @staticmethod
    def validate_disease_type(disease_type: str) -> bool:
        """Validate disease type"""
        if not disease_type or not disease_type.strip():
            raise ValidationError("Disease type not specified")
        
        # Get valid disease types from settings
        valid_types = settings.DISEASE_TYPES.keys()
        
        if disease_type not in valid_types:
            valid_str = ', '.join(valid_types)
            raise ValidationError(
                f"Invalid disease type '{disease_type}'. "
                f"Valid types: {valid_str}"
            )
        
        logger.info(f"Disease type validation passed: {disease_type}")
        return True