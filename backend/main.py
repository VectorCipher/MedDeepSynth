"""
FastAPI application entry point
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import asyncio
from app.core.config import settings
from app.core.logger import get_logger
from app.api.endpoints import disease_router
from app.utils.file_utils import FileUtils
from datetime import datetime

logger = get_logger(__name__)

# ============================================================================
# LIFESPAN EVENTS
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager"""
    
    # ===== STARTUP =====
    logger.info("=" * 80)
    logger.info("MedDeepSynth Application Starting")
    logger.info("=" * 80)
    logger.info(f"Environment: {settings.FASTAPI_ENV}")
    logger.info(f"Debug: {settings.DEBUG}")
    logger.info(f"Log Level: {settings.LOG_LEVEL}")
    logger.info(f"Ollama URL: {settings.OLLAMA_BASE_URL}")
    logger.info(f"Ollama Model: {settings.OLLAMA_MODEL}")
    
    # Ensure directories exist
    FileUtils.ensure_directories()
    logger.info("Directory structure verified")
    
    yield
    
    # ===== SHUTDOWN =====
    logger.info("=" * 80)
    logger.info("MedDeepSynth Application Shutting Down")
    logger.info("=" * 80)

# ============================================================================
# APPLICATION INITIALIZATION
# ============================================================================

def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    
    app = FastAPI(
        title="MedDeepSynth",
        description="Medical CT Deepfake Generation Platform using Ollama",
        version="1.0.0",
        lifespan=lifespan
    )
    
    # ===== MIDDLEWARE =====
    
    # CORS Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info(f"CORS configured for origins: {settings.CORS_ORIGINS}")
    
    # ===== ROUTES =====
    
    # Health check root endpoint
    @app.get("/", tags=["root"])
    async def root():
        """Root endpoint"""
        return {
            "success": True,
            "message": "Welcome to MedDeepSynth API",
            "version": "1.0.0",
            "timestamp": datetime.now().isoformat(),
            "documentation": "/docs",
            "endpoints": {
                "health": "/api/disease/health",
                "diseases": "/api/disease/list",
                "generate": "/api/disease/generate",
                "session": "/api/disease/session/{session_id}"
            }
        }
    
    # Disease routes
    app.include_router(disease_router)
    logger.info("Disease routes registered")
    
    # ===== ERROR HANDLERS =====
    
    @app.exception_handler(404)
    async def not_found_handler(request, exc):
        logger.warning(f"404 Not Found: {request.url.path}")
        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "message": "Endpoint not found",
                "code": "NOT_FOUND",
                "path": request.url.path
            }
        )
    
    @app.exception_handler(500)
    async def internal_error_handler(request, exc):
        logger.error(f"500 Internal Server Error: {str(exc)}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Internal server error",
                "code": "INTERNAL_ERROR"
            }
        )
    
    logger.info("Application initialization complete")
    return app

# ============================================================================
# CREATE APP INSTANCE
# ============================================================================

app = create_app()

# ============================================================================
# RUN DEVELOPMENT SERVER
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    logger.info(f"Starting Uvicorn server on {settings.HOST}:{settings.PORT}")
    
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.RELOAD,
        log_level=settings.LOG_LEVEL.lower()
    )