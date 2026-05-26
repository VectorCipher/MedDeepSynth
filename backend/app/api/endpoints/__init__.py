"""
API endpoints package initialization
"""

from app.api.endpoints.disease import router as disease_router

__all__ = ["disease_router"]