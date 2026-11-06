"""Main FastAPI application entry point for GrillMe."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import health, ingestion, interview, rag
from backend.app.core.config import settings
from backend.app.interview.dependencies import get_checkpointer_manager


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle resources."""
    yield
    # Safely close persistent SQLite checkpointer connections on shutdown
    try:
        get_checkpointer_manager().close()
    except Exception:
        pass


def create_application() -> FastAPI:
    """Instantiate and configure the FastAPI application."""
    application = FastAPI(
        title=settings.project_name,
        version=settings.version,
        description=settings.description,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Configure CORS middleware
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount routes
    application.include_router(health.router, prefix="/api")
    application.include_router(health.router)  # Also expose /health at top level
    application.include_router(ingestion.router, prefix="/api")
    application.include_router(rag.router, prefix="/api")
    application.include_router(interview.router, prefix="/api")

    @application.get("/", tags=["root"], summary="API root information")
    def root() -> dict[str, str]:
        """Root endpoint returning basic service information."""
        return {
            "name": settings.project_name,
            "version": settings.version,
            "status": "running",
            "docs": "/docs",
        }

    return application


app = create_application()
