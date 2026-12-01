"""
UseCase Registry for modular service architecture.

Maps usecase identifiers (from backend module catalog) to UseCase classes.
This allows services to dynamically instantiate the correct UseCase
based on configuration.

Usage:
    from shared.usecases import get_usecase_class, get_usecases_for_service

    # Get class for instantiation
    UseCase = get_usecase_class("consumption_counter")
    instance = UseCase(camera_name="cam_01", ...)

    # Get supported usecases for a service
    usecases = get_usecases_for_service("buffet")
    # -> ["consumption_counter", "people_counter", "showcooking", "passout", "weighing"]
"""
from shared.usecases.registry import (
    get_usecase_class,
    is_usecase_supported,
    get_supported_usecases,
    get_usecases_for_service,
    USECASE_REGISTRY,
)

__all__ = [
    "get_usecase_class",
    "is_usecase_supported",
    "get_supported_usecases",
    "get_usecases_for_service",
    "USECASE_REGISTRY",
]
