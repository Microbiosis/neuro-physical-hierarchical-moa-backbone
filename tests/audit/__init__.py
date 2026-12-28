"""Five-dimensional operator independence audit (relocated out of the operator package)."""

from importlib import import_module

__all__ = [
    "DOMAIN_OPERATOR_NAMES",
    "MODULE_FAMILIES",
    "STANDALONE_OPERATOR_FILES",
    "evaluate_all_13_domain_operators_independently",
    "evaluate_all_14_domain_operators_independently",
    "run_five_dimensional_operator_independence_verification",
    "verify_isolation_archive",
    "operator_independence_verification",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = import_module(".operator_independence_verification", __name__)
    if name == "operator_independence_verification":
        return mod
    return getattr(mod, name)


def __dir__() -> list[str]:
    return sorted(__all__)
