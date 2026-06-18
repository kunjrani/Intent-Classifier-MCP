"""Lazy loaders for optional third-party runtime dependencies."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any


def load_module(module_name: str, package_name: str | None = None) -> ModuleType:
    """Import an optional dependency or raise a clear installation error."""
    try:
        return import_module(module_name)
    except ImportError as exc:
        display_name = package_name or module_name
        raise RuntimeError(
            f"Missing optional dependency '{display_name}'. "
            "Install the project requirements before using this feature."
        ) from exc


def groq_client(api_key: str) -> Any:
    """Return a Groq client instance without requiring Groq at module import time."""
    groq_module = load_module("groq")
    return groq_module.Groq(api_key=api_key)


def load_faiss() -> ModuleType:
    """Return the FAISS module without requiring FAISS at module import time."""
    return load_module("faiss", "faiss-cpu")
