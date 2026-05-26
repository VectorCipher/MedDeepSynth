"""
Response formatting utilities
"""

from typing import Dict, Any, Optional
from datetime import datetime

def success_response(
    message: str,
    code: str = "SUCCESS",
    data: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """Create success response"""
    response = {
        "success": True,
        "message": message,
        "code": code,
        "timestamp": datetime.now().isoformat()
    }
    
    if data:
        response["data"] = data
    
    response.update(kwargs)
    return response

def error_response(
    message: str,
    code: str = "ERROR",
    error: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """Create error response"""
    response = {
        "success": False,
        "message": message,
        "code": code,
        "timestamp": datetime.now().isoformat()
    }
    
    if error:
        response["error"] = error
    
    if details:
        response["details"] = details
    
    response.update(kwargs)
    return response

def processing_response(
    session_id: str,
    message: str,
    progress: int = 0,
    **kwargs
) -> Dict[str, Any]:
    """Create processing response"""
    return success_response(
        message=message,
        code="PROCESSING",
        session_id=session_id,
        progress=progress,
        **kwargs
    )