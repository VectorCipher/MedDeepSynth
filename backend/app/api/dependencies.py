"""
Dependency injection for endpoints
"""

from fastapi import Depends, UploadFile, File, Form
from app.services.session_service import session_service
from app.services.ollama_service import ollama_service
from app.services.image_service import image_service
from app.services.disease_service import disease_service
from app.utils.validators import FileValidator, DiseaseValidator

async def validate_upload_file(file: UploadFile = File(...)):
    """Validate uploaded file"""
    FileValidator.validate_uploaded_file(file)
    return file

async def validate_disease_type(disease_type: str = Form(...)):
    """Validate disease type"""
    DiseaseValidator.validate_disease_type(disease_type)
    return disease_type

def get_session_service():
    """Get session service instance"""
    return session_service

def get_ollama_service():
    """Get Ollama service instance"""
    return ollama_service

def get_image_service():
    """Get image service instance"""
    return image_service

def get_disease_service():
    """Get disease service instance"""
    return disease_service