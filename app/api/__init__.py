from fastapi import APIRouter

from app.api import documents, evaluation, system, tasks

api_router = APIRouter()
api_router.include_router(system.router)
api_router.include_router(tasks.router)
api_router.include_router(documents.router)
api_router.include_router(evaluation.router)

__all__ = ["api_router"]
