"""Payload computation-graph operator family (`payload`)."""

from importlib import import_module

_SUBMODULES = {
    "payload_core",
    "payload_survival",
    "viral_operator",
    "viral_host_operator",
    "viral_ecology",
    "viral_lineage",
    "viral_recombination",
    "viral_spatial",
    "viral_channels",
}
_ATTR_TO_MODULE = {
    "ViralHostOperator": "viral_operator",
    "Edge": "viral_operator",
}

__all__ = [
    "ViralHostOperator",
    "Edge",
    "payload_core",
    "payload_survival",
    "viral_operator",
    "viral_host_operator",
    "viral_ecology",
    "viral_lineage",
    "viral_recombination",
    "viral_spatial",
    "viral_channels",
]


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    mod_name = _ATTR_TO_MODULE.get(name)
    if mod_name is not None:
        val = getattr(import_module(f".{mod_name}", __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))

SUPPORTS_TRITON: bool = False
