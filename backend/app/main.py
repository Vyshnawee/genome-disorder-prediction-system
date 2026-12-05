"""FastAPI main application entrypoint for AGDPM."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api import auth, dashboard, model_info, predictions, users
from .core.config import get_settings
from .core.logging import get_logger, setup_logging
from .database.base import Base
from .database.session import SessionLocal, engine
from .models import ModelMetadata, Patient, Prediction, User  # noqa: F401
from .services.ml_service import init_ml_service, sync_model_metadata_to_db


settings = get_settings()
setup_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Ensure database tables exist (also managed via Alembic migrations)
    Base.metadata.create_all(bind=engine)

    # Load serialized ML artifacts once at startup (never train at server startup)
    ml_service = init_ml_service()
    db = SessionLocal()
    try:
        sync_model_metadata_to_db(db, ml_service)
    finally:
        db.close()

    logger.info("AGDPM backend initialized successfully.")
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="REST API for Advanced Genetic Disorder Prediction Model Empowered with Deep Learning (AGDPM)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", tags=["System"])
def health_check():
    return {"status": "healthy", "version": settings.APP_VERSION}


app.include_router(auth.router, prefix="/api")
app.include_router(predictions.router, prefix="/api")
app.include_router(dashboard.router, prefix="/api")
app.include_router(model_info.router, prefix="/api")
app.include_router(users.router, prefix="/api")
