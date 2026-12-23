"""Five-dimensional operator independence audit (relocated out of the operator package)."""

from . import operator_independence_verification
from .operator_independence_verification import (
    DOMAIN_OPERATOR_NAMES,
    MODULE_FAMILIES,
    STANDALONE_OPERATOR_FILES,
    evaluate_all_13_domain_operators_independently,
    evaluate_all_14_domain_operators_independently,
    run_five_dimensional_operator_independence_verification,
    verify_isolation_archive,
)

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
