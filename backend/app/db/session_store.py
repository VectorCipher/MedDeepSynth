"""
In-memory session storage (can be replaced with database)
"""

from typing import Dict, Optional
from app.models.domain import Session
from app.core.logger import get_logger

logger = get_logger(__name__)

class SessionStore:
    """In-memory session store"""
    
    def __init__(self):
        self._sessions: Dict[str, Session] = {}
    
    def save(self, session: Session) -> None:
        """Save session"""
        self._sessions[session.session_id] = session
        logger.debug(f"Session saved: {session.session_id}")
    
    def get(self, session_id: str) -> Optional[Session]:
        """Get session by ID"""
        return self._sessions.get(session_id)
    
    def update(self, session: Session) -> None:
        """Update session"""
        if session.session_id in self._sessions:
            self._sessions[session.session_id] = session
            logger.debug(f"Session updated: {session.session_id}")
    
    def delete(self, session_id: str) -> bool:
        """Delete session"""
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.debug(f"Session deleted: {session_id}")
            return True
        return False
    
    def list_all(self) -> Dict[str, Session]:
        """List all sessions"""
        return self._sessions.copy()
    
    def clear(self) -> None:
        """Clear all sessions"""
        self._sessions.clear()
        logger.debug("All sessions cleared")

# Global instance
session_store = SessionStore()