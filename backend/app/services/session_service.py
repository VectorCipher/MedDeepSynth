"""
Session management service
"""

from typing import Dict, Optional
from datetime import datetime
from app.models.domain import Session
from app.core.logger import get_logger

logger = get_logger(__name__)

class SessionService:
    """Service for managing sessions"""
    
    def __init__(self):
        # In-memory session storage (replace with database later)
        self.sessions: Dict[str, Session] = {}
    
    def create_session(
        self,
        disease_type: str,
        disease_name: str,
        disease_code: str,
        original_image_path: str
    ) -> Session:
        """
        Create a new session
        
        Args:
            disease_type: Disease type code
            disease_name: Disease display name
            disease_code: Disease short code
            original_image_path: Path to original image
        
        Returns:
            Created Session
        """
        try:
            session = Session(
                disease_type=disease_type,
                disease_name=disease_name,
                disease_code=disease_code,
                status="initialized",
                original_image_path=original_image_path
            )
            
            self.sessions[session.session_id] = session
            logger.info(f"Session created: {session.session_id}")
            
            return session
        
        except Exception as e:
            logger.error(f"Error creating session: {str(e)}")
            raise
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """
        Get session by ID
        
        Args:
            session_id: Session ID
        
        Returns:
            Session or None
        """
        return self.sessions.get(session_id)
    
    def update_session(
        self,
        session_id: str,
        **kwargs
    ) -> Optional[Session]:
        """
        Update session data
        
        Args:
            session_id: Session ID
            **kwargs: Fields to update
        
        Returns:
            Updated Session or None
        """
        try:
            session = self.sessions.get(session_id)
            if not session:
                logger.warning(f"Session not found: {session_id}")
                return None
            
            # Update fields
            for key, value in kwargs.items():
                if hasattr(session, key):
                    setattr(session, key, value)
            
            # Update timestamp
            session.updated_at = datetime.now()
            
            logger.info(f"Session updated: {session_id}")
            return session
        
        except Exception as e:
            logger.error(f"Error updating session: {str(e)}")
            raise
    
    def update_progress(self, session_id: str, progress: int):
        """Update session progress"""
        return self.update_session(session_id, progress=progress)
    
    def update_status(self, session_id: str, status: str):
        """Update session status"""
        return self.update_session(session_id, status=status)
    
    def set_ollama_response(
        self,
        session_id: str,
        response: Dict
    ):
        """Set Ollama response"""
        return self.update_session(session_id, ollama_response=response)
    
    def set_error(self, session_id: str, error_message: str):
        """Set error on session"""
        return self.update_session(
            session_id,
            status="error",
            error_message=error_message
        )
    
    def delete_session(self, session_id: str) -> bool:
        """Delete session"""
        try:
            if session_id in self.sessions:
                del self.sessions[session_id]
                logger.info(f"Session deleted: {session_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error deleting session: {str(e)}")
            return False
    
    def list_sessions(self) -> Dict[str, Session]:
        """List all sessions"""
        return self.sessions.copy()
    
    def cleanup_old_sessions(self, timeout_seconds: int = 3600):
        """
        Clean up expired sessions
        
        Args:
            timeout_seconds: Sessions older than this are deleted
        """
        try:
            current_time = datetime.now()
            to_delete = []
            
            for session_id, session in self.sessions.items():
                time_diff = (current_time - session.updated_at).total_seconds()
                if time_diff > timeout_seconds:
                    to_delete.append(session_id)
            
            for session_id in to_delete:
                self.delete_session(session_id)
            
            logger.info(f"Cleaned up {len(to_delete)} old sessions")
        
        except Exception as e:
            logger.error(f"Error cleaning up sessions: {str(e)}")

# Global instance
session_service = SessionService()