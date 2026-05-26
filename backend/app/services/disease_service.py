"""
Disease management and generation service
"""

from typing import Dict, Optional
from app.core.config import settings
from app.prompts.generation_prompts import get_prompt, get_all_diseases
from app.services.session_service import session_service
from app.services.ollama_service import ollama_service
from app.services.image_generation_service import image_generation_service
from app.core.logger import get_logger

logger = get_logger(__name__)

class DiseaseService:
    """Service for disease-related operations"""
    
    @staticmethod
    def get_available_diseases() -> Dict:
        """Get all available diseases"""
        return get_all_diseases()
    
    @staticmethod
    def get_disease_info(disease_type: str) -> Optional[Dict]:
        """Get disease information"""
        diseases = DiseaseService.get_available_diseases()
        return diseases.get(disease_type)
    
    @staticmethod
    def validate_disease_type(disease_type: str) -> bool:
        """Validate disease type"""
        valid_types = settings.DISEASE_TYPES.keys()
        if disease_type not in valid_types:
            valid_str = ', '.join(valid_types)
            raise ValueError(
                f"Invalid disease type '{disease_type}'. "
                f"Valid types: {valid_str}"
            )
        return True
    
    @staticmethod
    def get_disease_metadata(disease_type: str) -> Dict:
        """Get disease metadata"""
        return settings.DISEASE_TYPES.get(disease_type, {})
    
    @staticmethod
    async def create_generation_session(
        image_path: str,
        disease_type: str
    ) -> Dict:
        """
        Create a new generation session
        
        Args:
            image_path: Path to uploaded image
            disease_type: Disease type
        
        Returns:
            Session data as dictionary
        """
        try:
            # Validate disease type
            DiseaseService.validate_disease_type(disease_type)
            
            # Get disease metadata
            disease_metadata = DiseaseService.get_disease_metadata(disease_type)
            
            logger.info(f"Creating session for disease: {disease_type}")
            
            # Create session
            session = session_service.create_session(
                disease_type=disease_type,
                disease_name=disease_metadata['name'],
                disease_code=disease_metadata['code'],
                original_image_path=image_path
            )
            
            # Update status
            session_service.update_status(session.session_id, "image_uploaded")
            session_service.update_progress(session.session_id, 10)
            
            logger.info(f"Generation session created: {session.session_id}")
            
            return session.to_dict()
        
        except Exception as e:
            logger.error(f"Error creating generation session: {str(e)}")
            raise
    
    @staticmethod
    async def send_to_ollama(
        session_id: str,
        image_path: str,
        disease_type: str
    ) -> Dict:
        """
        Send image to Ollama for analysis, then generate deepfake
        
        Args:
            session_id: Session ID
            image_path: Path to image
            disease_type: Disease type
        
        Returns:
            Generation response with paths
        """
        try:
            logger.info(f"[{session_id}] Starting generation pipeline for disease: {disease_type}")
            
            # ===== STEP 1: Get Ollama Analysis =====
            
            session_service.update_status(session_id, "llm_processing")
            session_service.update_progress(session_id, 25)
            
            # Get disease prompt
            prompt_data = get_prompt(disease_type)
            if not prompt_data:
                raise ValueError(f"No prompt found for disease: {disease_type}")
            
            prompt = prompt_data['prompt']
            logger.info(f"[{session_id}] Using prompt for disease: {disease_type}")
            
            # Send to Ollama for analysis
            ollama_response = await ollama_service.generate_with_image(
                image_path=image_path,
                prompt=prompt,
                session_id=session_id
            )
            
            # Save Ollama response
            session_service.set_ollama_response(session_id, ollama_response)
            
            if not ollama_response.get('success'):
                logger.error(f"[{session_id}] Ollama analysis failed")
                session_service.set_error(
                    session_id,
                    f"Ollama error: {ollama_response.get('error', 'Unknown error')}"
                )
                return ollama_response
            
            logger.info(f"[{session_id}] Ollama analysis completed")
            ollama_analysis = ollama_response.get('response', '')
            
            # ===== STEP 2: Generate Deepfake Image =====
            
            session_service.update_progress(session_id, 50)
            logger.info(f"[{session_id}] Starting deepfake image generation")
            
            success, output_path, error_msg = image_generation_service.generate_deepfake(
                original_image_path=image_path,
                disease_type=disease_type,
                session_id=session_id,
                ollama_analysis=ollama_analysis
            )
            
            if not success:
                logger.error(f"[{session_id}] Deepfake generation failed: {error_msg}")
                session_service.set_error(session_id, f"Image generation error: {error_msg}")
                return {
                    'success': False,
                    'error': error_msg,
                    'model': settings.OLLAMA_MODEL
                }
            
            logger.info(f"[{session_id}] Deepfake generated successfully: {output_path}")
            
            # ===== STEP 3: Update Session with Generated Image Path =====
            
            session_service.update_session(session_id, generated_image_path=output_path)
            session_service.update_progress(session_id, 80)
            
            # ===== STEP 4: Complete Generation =====
            
            session_service.update_status(session_id, "generation_complete")
            session_service.update_progress(session_id, 100)
            
            logger.info(f"[{session_id}] Complete generation pipeline finished successfully")
            
            return {
                'success': True,
                'status': 'completed',
                'model': settings.OLLAMA_MODEL,
                'original_image': image_path,
                'generated_image': output_path,
                'ollama_analysis': ollama_analysis,
                'message': 'Deepfake generation completed successfully'
            }
        
        except Exception as e:
            logger.error(f"[{session_id}] Error in generation pipeline: {str(e)}")
            session_service.set_error(session_id, str(e))
            return {
                'success': False,
                'error': str(e),
                'model': settings.OLLAMA_MODEL
            }

# Global instance
disease_service = DiseaseService()