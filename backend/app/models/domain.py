"""
Domain models
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any
from uuid import uuid4

@dataclass
class Session:
    """Session domain model"""
    session_id: str = field(default_factory=lambda: str(uuid4()))
    disease_type: str = ""
    disease_name: str = ""
    disease_code: str = ""
    status: str = "initialized"
    progress: int = 0
    original_image_path: str = ""
    generated_image_path: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    error_message: Optional[str] = None
    ollama_response: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'session_id': self.session_id,
            'disease_type': self.disease_type,
            'disease_name': self.disease_name,
            'disease_code': self.disease_code,
            'status': self.status,
            'progress': self.progress,
            'original_image_path': self.original_image_path,
            'generated_image_path': self.generated_image_path,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat(),
            'error_message': self.error_message,
            'ollama_response': self.ollama_response,
            'metadata': self.metadata
        }

@dataclass
class ImageInfo:
    """Image information domain model"""
    filename: str
    filepath: str
    filesize: int
    width: Optional[int] = None
    height: Optional[int] = None
    uploaded_at: datetime = field(default_factory=datetime.now)
    
    @property
    def filesize_mb(self) -> float:
        """Get file size in MB"""
        return round(self.filesize / 1024 / 1024, 2)
    
    @property
    def dimensions(self) -> Optional[str]:
        """Get dimensions string"""
        if self.width and self.height:
            return f"{self.width}x{self.height}"
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'filename': self.filename,
            'filesize': self.filesize,
            'filesize_mb': self.filesize_mb,
            'dimensions': self.dimensions,
            'uploaded_at': self.uploaded_at.isoformat()
        }