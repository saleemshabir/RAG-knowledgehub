"""Uvicorn compatibility entry point; application implementation remains in main_app."""
from app.main_app import app

__all__ = ["app"]
