"""
Disease generation endpoints
"""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse,FileResponse
from typing import Optional
from datetime import datetime
from app.services.image_service import image_service
from app.services.session_service import session_service
from app.services.disease_service import disease_service
from app.services.ollama_service import ollama_service
from app.models.schemas import (
    GenerateDeepfakeResponse,
    ListDiseasesResponse,
    DiseaseInfoResponse,
    SessionStatusResponse,
    ErrorResponse,
    HealthCheckResponse
)
from app.utils.validators import FileValidator, DiseaseValidator, ValidationError
from app.utils.response_utils import success_response, error_response
from app.core.logger import get_logger
from app.core.config import settings
import os
import uuid

logger = get_logger(__name__)
router = APIRouter(prefix="/api/disease", tags=["disease"])

# ============================================================================
# ENDPOINT 1: Health Check
# ============================================================================

@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint"""
    try:
        logger.info("Health check requested")
        
        # Check Ollama connection
        ollama_connected = await ollama_service.check_connection()
        model_available = await ollama_service.check_model_available()
        
        logger.info(f"Ollama connected: {ollama_connected}, Model available: {model_available}")
        
        return {
            "success": True,
            "status": "healthy" if (ollama_connected and model_available) else "warning",
            "service": "MedDeepSynth",
            "version": "1.0.0",
            "timestamp": datetime.now(),
            "ollama": {
                "connected": ollama_connected,
                "model_available": model_available,
                "model": settings.OLLAMA_MODEL
            }
        }
    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        raise HTTPException(status_code=500, detail="Health check failed")

# ============================================================================
# ENDPOINT 2: List Available Diseases
# ============================================================================

@router.get("/list", response_model=ListDiseasesResponse)
async def list_diseases():
    """Get list of available diseases"""
    try:
        logger.info("Disease list requested")
        
        diseases_dict = disease_service.get_available_diseases()
        
        # Format as required response model
        formatted_diseases = {
            key: DiseaseInfoResponse(
                code=key,
                name=value['name'],
                description=value['description'],
                category="lung_cancer"  # Default category
            )
            for key, value in diseases_dict.items()
        }
        
        logger.info(f"Returning {len(formatted_diseases)} diseases")
        
        return {
            "success": True,
            "message": "Available diseases retrieved successfully",
            "count": len(formatted_diseases),
            "diseases": formatted_diseases
        }
    
    except Exception as e:
        logger.error(f"Error listing diseases: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail={"success": False, "error": str(e), "code": "LIST_ERROR"}
        )

# ============================================================================
# ENDPOINT 3: Generate Deepfake (MAIN ENDPOINT)
# ============================================================================

@router.post("/generate", response_model=GenerateDeepfakeResponse, status_code=202)
async def generate_deepfake(
    file: UploadFile = File(...),
    disease_type: str = Form(...),
    background_tasks: BackgroundTasks = None
):
    """
    Main endpoint: Upload image and select disease
    
    Expected Form Data:
    - file: CT image file
    - disease_type: Disease type
    """
    session_id = None
    
    try:
        # ====== VALIDATION ======
        logger.info("Validating image and disease type...")
        
        try:
            FileValidator.validate_uploaded_file(file)
        except ValidationError as e:
            logger.warning(f"File validation failed: {str(e)}")
            raise HTTPException(
                status_code=400,
                detail=error_response(
                    message="File validation failed",
                    code="FILE_VALIDATION_ERROR",
                    error=str(e)
                )
            )
        
        try:
            DiseaseValidator.validate_disease_type(disease_type)
        except ValidationError as e:
            logger.warning(f"Disease type validation failed: {str(e)}")
            raise HTTPException(
                status_code=400,
                detail=error_response(
                    message="Disease type validation failed",
                    code="DISEASE_VALIDATION_ERROR",
                    error=str(e)
                )
            )
        
        # ====== SAVE IMAGE ======
        logger.info("Saving uploaded image...")
        image_path = image_service.save_uploaded_image(file, disease_type)
        image_info = image_service.get_image_info(image_path)
        
        # ====== CREATE SESSION ======
        logger.info("Creating generation session...")
        session_data = await disease_service.create_generation_session(
            image_path=image_path,
            disease_type=disease_type
        )
        session_id = session_data['session_id']
        
        # ====== SEND TO OLLAMA IN BACKGROUND ======
        if background_tasks:
            logger.info(f"Adding Ollama generation to background tasks...")
            background_tasks.add_task(
                _generate_deepfake_background,
                session_id=session_id,
                image_path=image_path,
                disease_type=disease_type
            )
        
        # ====== RESPONSE ======
        logger.info(f"Generation request accepted: {session_id}")
        
        return {
            "success": True,
            "message": "Image received and sent for deepfake generation",
            "code": "SUCCESS",
            "session_id": session_id,
            "disease_name": session_data['disease_name'],
            "disease_code": session_data['disease_code'],
            "disease_type": disease_type,
            "status": "processing",
            "progress": 10,
            "image_info": image_info.to_dict(),
            "ollama_status": "queued"
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in generate_deepfake: {str(e)}")
        
        # Clean up session if created
        if session_id:
            session_service.set_error(session_id, str(e))
        
        raise HTTPException(
            status_code=500,
            detail=error_response(
                message="Internal server error",
                code="GENERATION_ERROR",
                error=str(e)
            )
        )

# ============================================================================
# BACKGROUND TASK: Generate Deepfake with Ollama
# ============================================================================

async def _generate_deepfake_background(
    session_id: str,
    image_path: str,
    disease_type: str
):
    """Background task for Ollama generation"""
    try:
        logger.info(f"[{session_id}] Starting background Ollama generation")
        
        # Send to Ollama
        ollama_response = await disease_service.send_to_ollama(
            session_id=session_id,
            image_path=image_path,
            disease_type=disease_type
        )
        
        if ollama_response.get('success'):
            # Update session to completion
            session_service.update_status(session_id, "generation_complete")
            session_service.update_progress(session_id, 100)
            logger.info(f"[{session_id}] Deepfake generation completed")
        else:
            logger.error(f"[{session_id}] Ollama generation failed: {ollama_response}")
    
    except Exception as e:
        logger.error(f"[{session_id}] Background task error: {str(e)}")
        session_service.set_error(session_id, str(e))

# ============================================================================
# ENDPOINT 4: Get Session Status
# ============================================================================

@router.get("/session/{session_id}", response_model=SessionStatusResponse)
async def get_session_status(session_id: str):
    """Get current session status"""
    try:
        logger.info(f"Session status requested: {session_id}")
        
        session = session_service.get_session(session_id)
        
        if not session:
            logger.warning(f"Session not found: {session_id}")
            raise HTTPException(
                status_code=404,
                detail=error_response(
                    message="Session not found",
                    code="SESSION_NOT_FOUND",
                    error=f"No session with ID: {session_id}"
                )
            )
        
        return {
            "success": True,
            "session_id": session_id,
            "status": session.status,
            "progress": session.progress,
            "disease_name": session.disease_name,
            "disease_code": session.disease_code,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "session_data": {
                "session_id": session.session_id,
                "disease_type": session.disease_type,
                "disease_name": session.disease_name,
                "disease_code": session.disease_code,
                "status": session.status,
                "progress": session.progress,
                "original_image_path": session.original_image_path,
                "generated_image_path": session.generated_image_path,
                "created_at": session.created_at,
                "updated_at": session.updated_at
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting session status: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=error_response(
                message="Internal server error",
                code="SESSION_ERROR",
                error=str(e)
            )
        )
        


# ============================================================================
# ENDPOINT 5: Download Generated Deepfake Image
# ============================================================================

@router.get("/session/{session_id}/download-deepfake")
async def download_deepfake(session_id: str):
    """Download the generated deepfake image"""
    try:
        logger.info(f"Download deepfake requested: {session_id}")
        
        session = session_service.get_session(session_id)
        
        if not session:
            raise HTTPException(
                status_code=404,
                detail={"success": False, "error": "Session not found"}
            )
        
        if not session.generated_image_path:
            raise HTTPException(
                status_code=404,
                detail={"success": False, "error": "Deepfake image not yet generated"}
            )
        
        if not os.path.isfile(session.generated_image_path):
            raise HTTPException(
                status_code=404,
                detail={"success": False, "error": "Deepfake file not found"}
            )
        
        logger.info(f"Serving deepfake: {session.generated_image_path}")
        
        return FileResponse(
            path=session.generated_image_path,
            filename=os.path.basename(session.generated_image_path),
            media_type="image/png"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading deepfake: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# ENDPOINT 6: Get Complete Session with Paths
# ============================================================================

@router.get("/session/{session_id}/complete")
async def get_complete_session(session_id: str):
    """Get complete session info including all image paths"""
    try:
        logger.info(f"Complete session requested: {session_id}")
        
        session = session_service.get_session(session_id)
        
        if not session:
            raise HTTPException(
                status_code=404,
                detail=error_response(
                    message="Session not found",
                    code="SESSION_NOT_FOUND"
                )
            )
        
        # Check if files exist
        original_exists = os.path.isfile(session.original_image_path)
        generated_exists = (
            session.generated_image_path and 
            os.path.isfile(session.generated_image_path)
        )
        
        return {
            "success": True,
            "session_id": session_id,
            "disease": {
                "type": session.disease_type,
                "name": session.disease_name,
                "code": session.disease_code
            },
            "status": session.status,
            "progress": session.progress,
            "images": {
                "original": {
                    "path": session.original_image_path,
                    "exists": original_exists,
                    "download_url": f"/api/disease/session/{session_id}/download-original"
                },
                "deepfake": {
                    "path": session.generated_image_path,
                    "exists": generated_exists,
                    "download_url": f"/api/disease/session/{session_id}/download-deepfake" if generated_exists else None
                }
            },
            "ollama": {
                "response": session.ollama_response if session.ollama_response else None
            },
            "timestamps": {
                "created": session.created_at.isoformat(),
                "updated": session.updated_at.isoformat()
            },
            "error": session.error_message
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting complete session: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================================
# ENDPOINT 7: Download Original Image
# ============================================================================

@router.get("/session/{session_id}/download-original")
async def download_original(session_id: str):
    """Download the original uploaded image"""
    try:
        logger.info(f"Download original requested: {session_id}")
        
        session = session_service.get_session(session_id)
        
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        if not os.path.isfile(session.original_image_path):
            raise HTTPException(status_code=404, detail="Original image not found")
        
        return FileResponse(
            path=session.original_image_path,
            filename=os.path.basename(session.original_image_path)
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading original: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Add imports at the top if not already present
import os
from app.services.image_analysis_service import image_analysis_service
from app.services.annotation_service import annotation_service
from app.models.schemas import (
    ImageComparisonResponse,
    ComparisonAndAnnotationResponse,
    AnnotationResponse,
    RegionResponse,
    BoundingBoxResponse,
    PixelStatistics,
    VectorStatistics
)

# ============================================================================
# ENDPOINT 8: Compare Two Images (Original vs Deepfake)
# ============================================================================

@router.post("/compare-images")
async def compare_images(
    original_file: UploadFile = File(...),
    deepfake_file: UploadFile = File(...)
):
    """
    Compare original and deepfake images
    Detects differences and generates bounding boxes
    
    Expected Form Data:
    - original_file: Original CT image (without tumor)
    - deepfake_file: Deepfake CT image (with injected tumor)
    """
    original_path = None
    deepfake_path = None
    
    try:
        logger.info("Image comparison requested")
        
        # ===== VALIDATE FILES =====
        try:
            FileValidator.validate_uploaded_file(original_file)
            FileValidator.validate_uploaded_file(deepfake_file)
        except ValidationError as e:
            logger.warning(f"File validation failed: {str(e)}")
            raise HTTPException(
                status_code=400,
                detail=error_response(
                    message="File validation failed",
                    code="FILE_VALIDATION_ERROR",
                    error=str(e)
                )
            )
        
        # ===== SAVE FILES =====
        logger.info("Saving uploaded files for comparison")
        original_path = image_service.save_uploaded_image(original_file, "comparison_original")
        deepfake_path = image_service.save_uploaded_image(deepfake_file, "comparison_deepfake")
        
        # ===== PERFORM COMPARISON =====
        logger.info("Performing image comparison analysis")
        
        comparison_result = image_analysis_service.compare_images(
            original_path=original_path,
            deepfake_path=deepfake_path,
            threshold=15,
            min_area=100
        )
        
        if not comparison_result.get('success'):
            raise HTTPException(
                status_code=500,
                detail=error_response(
                    message="Image comparison failed",
                    code="COMPARISON_ERROR",
                    error=comparison_result.get('error', 'Unknown error')
                )
            )
        
        # ===== FORMAT RESPONSE =====
        logger.info(f"Comparison complete: {comparison_result.get('total_regions')} regions detected")
        
        return {
            "success": True,
            "message": "Image comparison completed successfully",
            "code": "SUCCESS",
            "comparison_results": comparison_result,
            "original_image_path": original_path,
            "deepfake_image_path": deepfake_path
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in compare_images: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=error_response(
                message="Internal server error",
                code="COMPARISON_ERROR",
                error=str(e)
            )
        )

# ============================================================================
# ENDPOINT 9: Compare Images and Generate Annotations
# ============================================================================

# ============================================================================
# ENDPOINT 9: Compare Images and Generate Annotations (NO DISEASE PARAM)
# ============================================================================

@router.post("/compare-and-annotate")
async def compare_and_annotate(
    original_file: UploadFile = File(...),
    deepfake_file: UploadFile = File(...)
):
    """
    Compare original and deepfake images, then generate medical annotations
    Automatically detects pathology from image analysis
    
    Expected Form Data:
    - original_file: Original CT image (without tumor)
    - deepfake_file: Deepfake CT image (with injected tumor)
    
    Disease type is auto-detected from image characteristics
    """
    original_path = None
    deepfake_path = None
    session_id = None
    
    try:
        logger.info("Image comparison and annotation requested (auto-detect disease)")
        
        # ===== VALIDATE INPUTS =====
        try:
            FileValidator.validate_uploaded_file(original_file)
            FileValidator.validate_uploaded_file(deepfake_file)
        except ValidationError as e:
            logger.warning(f"Validation failed: {str(e)}")
            raise HTTPException(
                status_code=400,
                detail=error_response(
                    message="Validation failed",
                    code="VALIDATION_ERROR",
                    error=str(e)
                )
            )
        
        # ===== CREATE SESSION =====
        session_id = str(uuid.uuid4())
        logger.info(f"[{session_id}] Created comparison session")
        
        # ===== SAVE FILES =====
        logger.info(f"[{session_id}] Saving comparison images")
        original_path = image_service.save_uploaded_image(original_file, "comparison_original")
        deepfake_path = image_service.save_uploaded_image(deepfake_file, "comparison_deepfake")
        
        # ===== PERFORM COMPARISON =====
        logger.info(f"[{session_id}] Performing image comparison")
        
        comparison_result = image_analysis_service.compare_images(
            original_path=original_path,
            deepfake_path=deepfake_path,
            threshold=15,
            min_area=100
        )
        
        if not comparison_result.get('success'):
            raise HTTPException(
                status_code=500,
                detail=error_response(
                    message="Image comparison failed",
                    code="COMPARISON_ERROR",
                    error=comparison_result.get('error')
                )
            )
        
        regions = comparison_result.get('regions', [])
        logger.info(f"[{session_id}] Found {len(regions)} regions for annotation")
        
        # ===== AUTO-DETECT DISEASE TYPE =====
        logger.info(f"[{session_id}] Auto-detecting disease type from image characteristics")
        
        detected_disease = await annotation_service.auto_detect_disease_type(
            original_path=original_path,
            deepfake_path=deepfake_path,
            regions=regions,
            session_id=session_id
        )
        
        logger.info(f"[{session_id}] Detected disease type: {detected_disease}")
        
        # ===== GENERATE ANNOTATIONS (NO DISEASE PARAM PASSED) =====
        logger.info(f"[{session_id}] Generating annotations for {len(regions)} regions")
        
        annotation_results = await annotation_service.generate_annotations_for_all_regions(
            detected_disease=detected_disease,  # Auto-detected, not user-provided
            regions=regions,
            session_id=session_id
        )
        
        if not annotation_results.get('success'):
            logger.warning(f"[{session_id}] Some annotations failed, but continuing...")
        
        # ===== FORMAT RESPONSE =====
        logger.info(f"[{session_id}] Comparison and annotation completed")
        
        return {
            "success": True,
            "message": "Image comparison and annotation completed successfully",
            "code": "SUCCESS",
            "session_id": session_id,
            "auto_detected_disease": {
                "disease_type": detected_disease,
                "disease_name": settings.DISEASE_TYPES.get(detected_disease, {}).get('name', 'Unknown'),
                "disease_code": settings.DISEASE_TYPES.get(detected_disease, {}).get('code', 'Unknown'),
                "detection_confidence": "automatic"
            },
            "comparison_results": comparison_result,
            "annotations": annotation_results.get('annotations', []),
            "total_regions": len(regions),
            "original_image_path": original_path,
            "deepfake_image_path": deepfake_path
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{session_id}] Error in compare_and_annotate: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=error_response(
                message="Internal server error",
                code="ANNOTATION_ERROR",
                error=str(e)
            )
        )
# ============================================================================
# ENDPOINT 10: Get Annotation Results
# ============================================================================

@router.get("/comparison/{session_id}/annotations")
async def get_comparison_annotations(session_id: str):
    """Get comparison and annotation results"""
    try:
        logger.info(f"Annotation results requested: {session_id}")
        
        # For now, return instruction to use compare-and-annotate endpoint
        return {
            "success": True,
            "message": "Use POST /compare-and-annotate endpoint to generate annotations",
            "session_id": session_id
        }
    
    except Exception as e:
        logger.error(f"Error getting annotations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))