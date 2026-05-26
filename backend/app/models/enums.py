"""
Enumerations for the application
"""

from enum import Enum

class DiseaseType(str, Enum):
    """Disease types"""
    ADENOCARCINOMA_RUL = "adenocarcinoma_rul"
    SQUAMOUS_CELL_HILUM = "squamous_cell_hilum"
    METASTATIC_BILATERAL = "metastatic_bilateral"

class SessionStatus(str, Enum):
    """Session status"""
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