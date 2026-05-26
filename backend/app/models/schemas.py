"""
Pydantic schemas for request/response validation
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, Any, List
from datetime import datetime
from enum import Enum

# ============ REQUEST SCHEMAS ============

class GenerateDeepfakeRequest(BaseModel):
    """Request for deepfake generation"""
    disease_type: str = Field(..., description="Type of disease to generate")
    
    class Config:
        json_schema_extra = {
            "example": {
                "disease_type": "adenocarcinoma_rul"
            }
        }

# ============ RESPONSE SCHEMAS ============

class DiseaseInfoResponse(BaseModel):
    """Disease information response"""
    code: str
    name: str
    description: str
    category: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "code": "ADC_RUL",
                "name": "Adenocarcinoma – Right Upper Lobe",
                "description": "Part-solid nodule with spiculated margins",
                "category": "lung_cancer"
            }
        }

class ImageInfoResponse(BaseModel):
    """Image information response"""
    filename: str
    filesize: int
    filesize_mb: float
    dimensions: Optional[str]
    uploaded_at: datetime
    
    class Config:
        json_schema_extra = {
            "example": {
                "filename": "ct_image.jpg",
                "filesize": 5242880,
                "filesize_mb": 5.0,
                "dimensions": "512x512",
                "uploaded_at": "2024-01-15T10:30:00"
            }
        }

class SessionDataResponse(BaseModel):
    """Session data response"""
    session_id: str
    disease_type: str
    disease_name: str
    disease_code: str
    status: str
    progress: int = 0
    original_image_path: str
    generated_image_path: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "disease_type": "adenocarcinoma_rul",
                "disease_name": "Adenocarcinoma – Right Upper Lobe",
                "disease_code": "ADC_RUL",
                "status": "llm_processing",
                "progress": 50,
                "original_image_path": "/uploads/temp/image.jpg",
                "generated_image_path": None,
                "created_at": "2024-01-15T10:30:00",
                "updated_at": "2024-01-15T10:31:00"
            }
        }

class GenerateDeepfakeResponse(BaseModel):
    """Deepfake generation response"""
    success: bool
    message: str
    code: str
    session_id: str
    disease_name: str
    disease_code: str
    disease_type: str
    status: str
    progress: int = 0
    image_info: Optional[ImageInfoResponse] = None
    ollama_status: Optional[str] = None
    error: Optional[str] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "Image received and sent for deepfake generation",
                "code": "SUCCESS",
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "disease_name": "Adenocarcinoma – Right Upper Lobe",
                "disease_code": "ADC_RUL",
                "disease_type": "adenocarcinoma_rul",
                "status": "llm_processing",
                "progress": 50,
                "image_info": {
                    "filename": "ct_image.jpg",
                    "filesize": 5242880,
                    "filesize_mb": 5.0,
                    "dimensions": "512x512",
                    "uploaded_at": "2024-01-15T10:30:00"
                },
                "ollama_status": "processing"
            }
        }

class SessionStatusResponse(BaseModel):
    """Session status response"""
    success: bool
    session_id: str
    status: str
    progress: int
    disease_name: str
    disease_code: str
    created_at: datetime
    updated_at: datetime
    session_data: Optional[SessionDataResponse] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "status": "llm_processing",
                "progress": 50,
                "disease_name": "Adenocarcinoma – Right Upper Lobe",
                "disease_code": "ADC_RUL",
                "created_at": "2024-01-15T10:30:00",
                "updated_at": "2024-01-15T10:31:00"
            }
        }

class ListDiseasesResponse(BaseModel):
    """List diseases response"""
    success: bool
    message: str
    count: int
    diseases: Dict[str, DiseaseInfoResponse]
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "Available diseases retrieved successfully",
                "count": 3,
                "diseases": {
                    "adenocarcinoma_rul": {
                        "code": "ADC_RUL",
                        "name": "Adenocarcinoma – Right Upper Lobe",
                        "description": "Part-solid nodule with spiculated margins",
                        "category": "lung_cancer"
                    }
                }
            }
        }

class ErrorResponse(BaseModel):
    """Error response"""
    success: bool = False
    message: str
    code: str
    error: Optional[str] = None
    details: Optional[Dict[str, Any]] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": False,
                "message": "Validation error",
                "code": "VALIDATION_ERROR",
                "error": "Invalid disease type",
                "details": {"disease_type": "adenocarcinoma_invalid"}
            }
        }

class HealthCheckResponse(BaseModel):
    """Health check response"""
    success: bool = True
    status: str
    service: str
    version: str
    timestamp: datetime
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "status": "healthy",
                "service": "MedDeepSynth",
                "version": "1.0.0",
                "timestamp": "2024-01-15T10:30:00"
            }
        }

# Add at the end of schemas.py file

# ============ IMAGE COMPARISON SCHEMAS ============

class ComparisonRequest(BaseModel):
    """Request model for image comparison"""
    original_image_path: str = Field(..., description="Path to original image")
    deepfake_image_path: str = Field(..., description="Path to deepfake image")
    disease_type: str = Field(..., description="Disease type for annotation")
    threshold: int = Field(15, description="Pixel difference threshold (0-255)")
    min_area: int = Field(100, description="Minimum region area in pixels")

class BoundingBoxResponse(BaseModel):
    """Bounding box response model"""
    x1: int
    y1: int
    x2: int
    y2: int
    width: int
    height: int
    confidence: float
    area: int

class PixelStatistics(BaseModel):
    """Pixel statistics model"""
    total_pixels: int
    differing_pixels: int
    difference_percentage: float

class VectorStatistics(BaseModel):
    """Vector statistics model"""
    mean_gradient_change: float
    std_gradient_change: float
    max_gradient_change: float

class RegionResponse(BaseModel):
    """Single region response"""
    bounding_box: BoundingBoxResponse
    pixel_difference_count: int
    pixel_difference_percentage: float
    intensity_change_mean: float
    intensity_change_std: float
    region_type: str

class ImageComparisonResponse(BaseModel):
    """Image comparison response model"""
    success: bool
    total_regions: int
    image_dimensions: Dict[str, int]
    pixel_statistics: PixelStatistics
    regions: List[RegionResponse]
    bounding_boxes: List[BoundingBoxResponse]
    vector_statistics: VectorStatistics
    error: Optional[str] = None

class AnnotationRequest(BaseModel):
    """Request model for annotation generation"""
    original_image_path: str
    deepfake_image_path: str
    disease_type: str
    generate_annotations: bool = True

class AnnotationResponse(BaseModel):
    """Single annotation response"""
    success: bool
    disease_type: str
    bounding_box: Optional[BoundingBoxResponse] = None
    analysis: Optional[str] = None
    model: str
    confidence: Optional[float] = None
    error: Optional[str] = None

class ComparisonAndAnnotationResponse(BaseModel):
    """Complete comparison and annotation response"""
    success: bool
    comparison_results: ImageComparisonResponse
    annotations: List[AnnotationResponse] = []
    total_regions_analyzed: int
    error: Optional[str] = None