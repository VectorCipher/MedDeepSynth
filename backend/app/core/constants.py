"""
Application constants
"""

from enum import Enum
from typing import Dict

class DiseaseType(str, Enum):
    """Disease types enum"""
    ADENOCARCINOMA_RUL = "adenocarcinoma_rul"
    SQUAMOUS_CELL_HILUM = "squamous_cell_hilum"
    METASTATIC_BILATERAL = "metastatic_bilateral"

class SessionStatus(str, Enum):
    """Session status enum"""
    INITIALIZED = "initialized"
    IMAGE_UPLOADED = "image_uploaded"
    LLM_PROCESSING = "llm_processing"
    GENERATION_COMPLETE = "generation_complete"
    ANALYSIS_COMPLETE = "analysis_complete"
    ERROR = "error"

class ProcessingStage(str, Enum):
    """Processing stages"""
    UPLOAD = "upload"
    VALIDATION = "validation"
    LLM_REQUEST = "llm_request"
    IMAGE_GENERATION = "image_generation"
    ANALYSIS = "analysis"
    COMPLETE = "complete"

# Disease Metadata
DISEASE_METADATA = {
    DiseaseType.ADENOCARCINOMA_RUL: {
        "name": "Adenocarcinoma – Right Upper Lobe",
        "code": "ADC_RUL",
        "category": "lung_cancer",
        "description": "Part-solid nodule with spiculated margins in right upper lobe"
    },
    DiseaseType.SQUAMOUS_CELL_HILUM: {
        "name": "Squamous Cell Carcinoma – Left Hilum",
        "code": "SCC_LH",
        "category": "lung_cancer",
        "description": "Cavitary mass with post-obstructive atelectasis at left hilum"
    },
    DiseaseType.METASTATIC_BILATERAL: {
        "name": "Metastatic Lung Disease – Bilateral Nodules",
        "code": "MLD_BIL",
        "category": "metastatic",
        "description": "Multiple bilateral nodules with primary lesion in right lower lobe"
    }
}

# Message Templates
MESSAGES = {
    "FILE_REQUIRED": "No file provided",
    "INVALID_FILE_TYPE": "File type not allowed. Allowed types: {extensions}",
    "FILE_TOO_LARGE": "File size exceeds maximum allowed size",
    "INVALID_DISEASE_TYPE": "Invalid disease type. Valid types: {types}",
    "DISEASE_REQUIRED": "Disease type not specified",
    "SESSION_NOT_FOUND": "Session not found",
    "GENERATION_SUCCESS": "Deepfake generation request received successfully",
    "OLLAMA_CONNECTION_ERROR": "Failed to connect to Ollama service",
    "OLLAMA_GENERATION_ERROR": "Error generating image with Ollama",
}

# Response Codes
RESPONSE_CODES = {
    "SUCCESS": "SUCCESS",
    "PROCESSING": "PROCESSING",
    "VALIDATION_ERROR": "VALIDATION_ERROR",
    "FILE_ERROR": "FILE_ERROR",
    "DISEASE_ERROR": "DISEASE_ERROR",
    "SESSION_ERROR": "SESSION_ERROR",
    "OLLAMA_ERROR": "OLLAMA_ERROR",
    "INTERNAL_ERROR": "INTERNAL_ERROR",
}