"""
Unified UseCase Registry for all services.

Maps usecase identifiers to UseCase classes for dynamic instantiation.
Defines which usecases are available for each service type.

Updated: 2026-06-02 for unified Buffet/Restaurant architecture.
"""
from typing import Type


def _lazy_import_usecase(usecase_key: str):
    """
    Lazy import of UseCase classes to avoid circular imports
    and heavy module loading at startup.
    """
    if usecase_key == "consumption_counter":
        from usecases.consumption_counter.use_case import UseCase
        return UseCase

    elif usecase_key == "people_counter":
        from usecases.people_counter.use_case import PeopleCounterUseCase
        return PeopleCounterUseCase

    elif usecase_key == "showcooking":
        from usecases.showcooking.use_case import ShowCookingUseCaseFactory
        return ShowCookingUseCaseFactory

    elif usecase_key == "passout":
        from usecases.passout.use_case import PassoutUseCase
        return PassoutUseCase

    elif usecase_key == "weighing":
        from usecases.weighing.use_case import WeighingUseCase
        return WeighingUseCase

    else:
        raise ValueError(f"Unknown usecase: {usecase_key}")


# Static registry for quick lookup (keys only, classes loaded lazily)
USECASE_REGISTRY = {
    # === VIDEO-BASED USECASES (require camera) ===
    # Consumption counter - tray interaction tracking in buffet lines
    "consumption_counter": "usecases.consumption_counter.use_case.UseCase",

    # People counter - visitor in/out detection
    "people_counter": "usecases.people_counter.use_case.PeopleCounterUseCase",

    # Showcooking - demo/showcase mode
    "showcooking": "usecases.showcooking.use_case.ShowCookingUseCaseFactory",

    # Passout - mesa de pase with zone-based tray tracking
    # Requires camera + scale (SIRU streaming)
    "passout": "usecases.passout.use_case.PassoutUseCase",

    # === SCALE-ONLY USECASES (no camera required) ===
    # Weighing - simple stable weight registration
    "weighing": "usecases.weighing.use_case.WeighingUseCase",
}

# Service-specific usecase availability
SERVICE_USECASES = {
    "buffet": [
        "consumption_counter",
        "people_counter",
        "showcooking",
        "passout",
        "weighing",
    ],
    "restaurant": [
        "passout",
        "weighing",
    ],
}


def get_usecase_class(usecase_key: str) -> Type:
    """
    Get the UseCase class for a given usecase identifier.

    Parameters
    ----------
    usecase_key : str
        Usecase identifier from backend module catalog
        (e.g., "consumption_counter", "people_counter", "passout")

    Returns
    -------
    type
        UseCase class constructor

    Raises
    ------
    ValueError
        If usecase_key is not registered
    """
    if usecase_key not in USECASE_REGISTRY:
        available = ", ".join(USECASE_REGISTRY.keys())
        raise ValueError(
            f"Unknown usecase: '{usecase_key}'. "
            f"Available: {available}"
        )
    return _lazy_import_usecase(usecase_key)


def is_usecase_supported(usecase_key: str) -> bool:
    """
    Check if a usecase is supported.

    Parameters
    ----------
    usecase_key : str
        Usecase identifier to check

    Returns
    -------
    bool
        True if usecase is registered, False otherwise
    """
    return usecase_key in USECASE_REGISTRY


def get_supported_usecases() -> list[str]:
    """
    Get list of all supported usecase identifiers.

    Returns
    -------
    list[str]
        List of registered usecase keys
    """
    return list(USECASE_REGISTRY.keys())


def get_usecases_for_service(service_name: str) -> list[str]:
    """
    Get list of usecases supported by a specific service.

    Parameters
    ----------
    service_name : str
        Service name ("buffet" or "restaurant")

    Returns
    -------
    list[str]
        List of usecase keys supported by the service
    """
    return SERVICE_USECASES.get(service_name.lower(), [])


def filter_usecases_for_service(
    requested_usecases: list[str],
    service_name: str
) -> list[str]:
    """
    Filter a list of requested usecases to only those supported by a service.

    Parameters
    ----------
    requested_usecases : list[str]
        List of usecase keys requested by configuration
    service_name : str
        Service name ("buffet" or "restaurant")

    Returns
    -------
    list[str]
        Filtered list containing only supported usecases
    """
    supported = set(get_usecases_for_service(service_name))
    return [uc for uc in requested_usecases if uc in supported]
