"""
Interdisciplinary Hybrid MoA Operator Suite (`hybrid_moa_vl_operator_suite`).

Organizes each standalone operator into its own subpackage directory alongside grouped
families (`payload/`, `schrodinger_wpdu_operators/`); there is no orchestration layer
and no test/audit scripts bundled inside the operator package. All tests, physical
self-checks (P1–P45 and 14 lattice/QFT verification modules), and the 5D independence
audit live under `tests/`.

Lazy zero-side-effect package initializer:
1. Importing the package or any single operator does **not** import or parse unrelated
   operator modules, so a failure in an unrelated module cannot break this operator.
2. Accessing `__all__` or a top-level re-exported symbol lazily builds an AST-based
   symbol index (skipping unparseable files) and imports only the single module that
   defines the requested symbol.
3. Strictly uses grouped subpackage paths (no legacy flat leaf module aliases).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import pkgutil
from types import ModuleType
from typing import Dict, List, Optional, Tuple

_MISSING = object()
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_OPTIONAL_EXTERNAL_DEPS = {"torch", "triton", "scipy"}
_CLI_ONLY_SYMBOLS = {"main"}
_SKIP_MODULE_ALIASES = {"torch", "nn", "F", "np", "HAS_TORCH", "HAS_NUMBA", "HAS_TRITON", "LN2", "SSA_FORWARD_IR_SPEC"}
_CANONICAL_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ViralHostOperator": ("payload.viral_operator", "payload.viral_operator"),
    "Edge": ("payload.viral_operator", "payload.viral_operator"),
    "RMSNorm": ("moa_operators.moa_operators", "moa_operators.moa_operators"),
}
_LOADED_MODULES: Dict[str, ModuleType] = {}
_SYMBOL_TO_MODULE: Optional[Dict[str, Tuple[str, str]]] = None
_AMBIGUOUS_EXPORTS: Optional[Dict[str, Tuple[str, ...]]] = None
_CACHED_ALL: Optional[List[str]] = None


def _discover_leaf_modules() -> List[Tuple[str, str, str]]:
    """Discover `(subpkg_name, leaf_name, rel_mod_path)` entries without importing them."""
    entries: List[Tuple[str, str, str]] = []
    for pkg_info in pkgutil.iter_modules([_PKG_DIR]):
        if pkg_info.name.startswith("_"):
            continue
        if pkg_info.ispkg:
            subpkg_dir = os.path.join(_PKG_DIR, pkg_info.name)
            for mod_info in pkgutil.iter_modules([subpkg_dir]):
                if not mod_info.ispkg and not mod_info.name.startswith("_"):
                    entries.append(
                        (pkg_info.name, mod_info.name, f"{pkg_info.name}.{mod_info.name}")
                    )
        else:
            entries.append(("", pkg_info.name, pkg_info.name))

    def _sort_key(entry: Tuple[str, str, str]) -> tuple:
        subpkg_name, leaf_name, rel_path = entry
        if leaf_name.startswith("moa_"):
            return (0, rel_path)
        if leaf_name.endswith(("_operators", "_kernels")):
            return (1, rel_path)
        if "architecture" in leaf_name:
            return (2, rel_path)
        return (3, rel_path)

    return sorted(entries, key=_sort_key)


def _load_submodule(rel_mod_path: str) -> ModuleType:
    if __package__:
        return importlib.import_module(f".{rel_mod_path}", __package__)
    return importlib.import_module(rel_mod_path)


def _resolve_symbol_from_module(mod: ModuleType, name: str) -> object:
    """Resolve `name` from `mod` or its nested `*Kernels`/`*Simulator`/`*Engine` classes."""
    val = getattr(mod, name, _MISSING)
    if val is not _MISSING:
        return val
    for _, cls_obj in inspect.getmembers(mod, inspect.isclass):
        if getattr(cls_obj, "__module__", None) == mod.__name__:
            nested = getattr(cls_obj, name, _MISSING)
            if nested is not _MISSING:
                return nested
    return _MISSING


def _is_optional_dep_missing(exc: ModuleNotFoundError) -> bool:
    top_name = (exc.name or "").split(".")[0]
    return top_name in _OPTIONAL_EXTERNAL_DEPS


def _walk_module_scope(stmts: list[ast.stmt], names: List[str]) -> None:
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_") and node.name not in _CLI_ONLY_SYMBOLS:
                names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("_"):
                names.append(node.name)
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("simulate_"):
                    names.append(item.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and not target.id.startswith("_")
                    and target.id not in _CLI_ONLY_SYMBOLS
                ):
                    names.append(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            n = node.target.id
            if not n.startswith("_") and n not in _CLI_ONLY_SYMBOLS:
                names.append(n)
        elif isinstance(node, ast.If):
            _walk_module_scope(node.body, names)
            _walk_module_scope(node.orelse, names)
        elif isinstance(node, ast.Try):
            _walk_module_scope(node.body, names)
            for handler in node.handlers:
                _walk_module_scope(handler.body, names)
            _walk_module_scope(node.orelse, names)
            _walk_module_scope(node.finalbody, names)


def _ast_module_exports(path: str, *, exclude_version: bool = False) -> Tuple[List[str], List[str]]:
    """Return `(symbols, simulate_methods)` from `path` without executing it."""
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            tree = ast.parse(fh.read(), filename=path)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return [], []

    literal_all: Optional[List[str]] = None
    for node in tree.body:
        val_node = None
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            val_node = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
        ):
            val_node = node.value
        if val_node is not None:
            try:
                parsed = ast.literal_eval(val_node)
            except (ValueError, TypeError, SyntaxError):
                parsed = None
            if isinstance(parsed, (list, tuple)):
                literal_all = [
                    str(s)
                    for s in parsed
                    if isinstance(s, str)
                    and not s.startswith("_")
                    and s not in _CLI_ONLY_SYMBOLS
                    and (not exclude_version or s != "__version__")
                ]
                break

    sim_methods: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("simulate_"):
                    sim_methods.append(item.name)

    if literal_all is not None:
        return literal_all, sim_methods

    discovered: List[str] = []
    _walk_module_scope(tree.body, discovered)
    return discovered, sim_methods


def _ensure_symbol_index() -> Tuple[Dict[str, Tuple[str, str]], Dict[str, Tuple[str, ...]], List[str]]:
    """Lazily build the AST-based symbol -> module index without importing submodules."""
    global _SYMBOL_TO_MODULE, _AMBIGUOUS_EXPORTS, _CACHED_ALL
    if (
        _SYMBOL_TO_MODULE is not None
        and _AMBIGUOUS_EXPORTS is not None
        and _CACHED_ALL is not None
    ):
        return _SYMBOL_TO_MODULE, _AMBIGUOUS_EXPORTS, _CACHED_ALL

    candidates: Dict[str, List[Tuple[str, str]]] = {}
    order: List[str] = []
    for subpkg_name, _leaf_name, rel_mod_path in _discover_leaf_modules():
        if subpkg_name == "spin_chirality":
            init_path = os.path.join(_PKG_DIR, "spin_chirality", "__init__.py")
            syms, _ = _ast_module_exports(init_path, exclude_version=True)
            source_rel = "spin_chirality"
            leaf_path = os.path.join(_PKG_DIR, rel_mod_path.replace(".", os.sep) + ".py")
            _, sim_methods = _ast_module_exports(leaf_path)
        else:
            leaf_path = os.path.join(_PKG_DIR, rel_mod_path.replace(".", os.sep) + ".py")
            syms, sim_methods = _ast_module_exports(leaf_path)
            source_rel = rel_mod_path

        for sym in (*syms, *sim_methods):
            if sym in _SKIP_MODULE_ALIASES:
                continue
            target = (rel_mod_path, rel_mod_path) if sym in sim_methods and sym not in syms else (source_rel, rel_mod_path)
            bucket = candidates.get(sym)
            if bucket is None:
                candidates[sym] = [target]
                order.append(sym)
            elif target not in bucket:
                bucket.append(target)

    index: Dict[str, Tuple[str, str]] = {}
    ambiguous: Dict[str, Tuple[str, ...]] = {}
    all_names: List[str] = []
    for sym in order:
        owners = candidates[sym]
        if sym in _CANONICAL_EXPORTS:
            index[sym] = _CANONICAL_EXPORTS[sym]
            all_names.append(sym)
        elif len(owners) == 1:
            index[sym] = owners[0]
            all_names.append(sym)
        else:
            ambiguous[sym] = tuple(sorted({src for src, _ in owners}))

    _SYMBOL_TO_MODULE = index
    _AMBIGUOUS_EXPORTS = ambiguous
    _CACHED_ALL = all_names
    return index, ambiguous, all_names


def __getattr__(name: str) -> object:
    """PEP 562 lazy lookup for `__all__` and exported operator symbols."""
    if name == "__all__":
        _, _, all_names = _ensure_symbol_index()
        return list(all_names)
    if name.startswith("_") or name in _CLI_ONLY_SYMBOLS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    index, ambiguous, _ = _ensure_symbol_index()
    if name in ambiguous:
        owners = ", ".join(ambiguous[name])
        raise AttributeError(
            f"Ambiguous top-level symbol {name!r} is exported by multiple modules "
            f"({owners}); import it explicitly from the desired submodule."
        )
    entry = index.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    source_rel, leaf_rel = entry
    try:
        mod = _LOADED_MODULES.get(source_rel)
        if mod is None:
            mod = _load_submodule(source_rel)
            _LOADED_MODULES[source_rel] = mod
    except ModuleNotFoundError as exc:
        if _is_optional_dep_missing(exc):
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        raise

    val = _resolve_symbol_from_module(mod, name)
    if val is _MISSING and source_rel != leaf_rel:
        try:
            leaf_mod = _LOADED_MODULES.get(leaf_rel)
            if leaf_mod is None:
                leaf_mod = _load_submodule(leaf_rel)
                _LOADED_MODULES[leaf_rel] = leaf_mod
        except ModuleNotFoundError as exc:
            if _is_optional_dep_missing(exc):
                raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
            raise
        val = _resolve_symbol_from_module(leaf_mod, name)

    if val is _MISSING or isinstance(val, ModuleType):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = val
    return val


def __dir__() -> List[str]:
    _, _, all_names = _ensure_symbol_index()
    return sorted(set(globals().keys()) | set(all_names))
