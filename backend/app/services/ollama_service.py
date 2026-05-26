"""
Ollama service for image generation using qwen2.5:9b model
"""

import httpx
import asyncio
import base64
from typing import Dict, Any, Optional
from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)

class OllamaService:
    """Service for interacting with Ollama"""
    
    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL
        self.model = settings.OLLAMA_MODEL
        self.timeout = settings.OLLAMA_TIMEOUT
    
    async def check_connection(self) -> bool:
        """Check if Ollama is running and accessible"""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                return response.status_code == 200
        except Exception as e:
            logger.error(f"Ollama connection check failed: {str(e)}")
            return False
    
    async def check_model_available(self) -> bool:
        """Check if the specified model is available"""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    model_names = [m.get("name") for m in models]
                    is_available = any(self.model in name for name in model_names)
                    logger.info(f"Model {self.model} available: {is_available}")
                    return is_available
            return False
        except Exception as e:
            logger.error(f"Failed to check model availability: {str(e)}")
            return False
    
    async def encode_image_to_base64(self, image_path: str) -> str:
        """Encode image file to base64"""
        try:
            with open(image_path, 'rb') as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Error encoding image to base64: {str(e)}")
            raise
    
    async def generate_with_image(
        self,
        image_path: str,
        prompt: str,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Send image and prompt to Ollama for analysis/generation
        
        Args:
            image_path: Path to the CT image
            prompt: Generation prompt
            session_id: Session ID for logging
        
        Returns:
            Response from Ollama
        """
        try:
            logger.info(f"[{session_id}] Starting Ollama generation request")
            
            # Check connection
            is_connected = await self.check_connection()
            if not is_connected:
                raise Exception("Cannot connect to Ollama service")
            
            # Check model availability
            is_available = await self.check_model_available()
            if not is_available:
                raise Exception(f"Model {self.model} not available in Ollama")
            
            # Encode image
            logger.info(f"[{session_id}] Encoding image to base64")
            image_base64 = await self.encode_image_to_base64(image_path)
            
            # Prepare request payload
            payload = {
                "model": self.model,
                "prompt": prompt,
                "images": [image_base64],
                "stream": False
            }
            
            logger.info(f"[{session_id}] Sending request to Ollama model: {self.model}")
            
            # Send request
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                )
            
            if response.status_code != 200:
                logger.error(f"[{session_id}] Ollama request failed: {response.text}")
                raise Exception(f"Ollama request failed with status {response.status_code}")
            
            result = response.json()
            
            logger.info(f"[{session_id}] Ollama generation completed successfully")
            
            return {
                'success': True,
                'status': 'completed',
                'model': self.model,
                'response': result.get('response', ''),
                'done': result.get('done', True),
                'eval_count': result.get('eval_count', 0),
                'eval_duration': result.get('eval_duration', 0),
                'load_duration': result.get('load_duration', 0),
                'prompt_eval_count': result.get('prompt_eval_count', 0),
                'prompt_eval_duration': result.get('prompt_eval_duration', 0),
            }
        
        except Exception as e:
            logger.error(f"[{session_id}] Error in Ollama generation: {str(e)}")
            return {
                'success': False,
                'status': 'error',
                'error': str(e),
                'model': self.model
            }
    
    async def generate_text(
        self,
        prompt: str,
        session_id: str
    ) -> Dict[str, Any]:
        """
        Send text prompt to Ollama (without image)
        
        Args:
            prompt: Text prompt
            session_id: Session ID for logging
        
        Returns:
            Response from Ollama
        """
        try:
            logger.info(f"[{session_id}] Starting Ollama text generation")
            
            # Check connection
            is_connected = await self.check_connection()
            if not is_connected:
                raise Exception("Cannot connect to Ollama service")
            
            # Prepare request
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False
            }
            
            logger.info(f"[{session_id}] Sending text request to Ollama")
            
            # Send request
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload
                )
            
            if response.status_code != 200:
                logger.error(f"[{session_id}] Ollama text request failed: {response.text}")
                raise Exception(f"Ollama request failed with status {response.status_code}")
            
            result = response.json()
            
            logger.info(f"[{session_id}] Ollama text generation completed")
            
            return {
                'success': True,
                'status': 'completed',
                'model': self.model,
                'response': result.get('response', ''),
                'done': result.get('done', True),
            }
        
        except Exception as e:
            logger.error(f"[{session_id}] Error in Ollama text generation: {str(e)}")
            return {
                'success': False,
                'status': 'error',
                'error': str(e),
                'model': self.model
            }

# Global instance
ollama_service = OllamaService()